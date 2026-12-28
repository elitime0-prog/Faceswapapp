import AVFoundation
import CoreML
import CoreVideo
import Foundation
import UIKit

struct FaceDetection {
    let bbox: CGRect
    let keypoints: [CGPoint] // left eye, right eye, nose, left mouth, right mouth
    let score: Float
}

enum PipelineError: LocalizedError {
    case noFaceInSource(String)
    case modelMissing(String)
    case invalidVideo(String)
    case processingFailed(String)

    var errorDescription: String? {
        switch self {
        case .noFaceInSource(let diagnostic):
            return "No face found in the source image (\(diagnostic)). Pick a clear, front-facing photo."
        case .modelMissing(let name):
            return "Missing CoreML model: \(name). Run Tools/convert_models.py on a Mac, then rebuild."
        case .invalidVideo(let message):
            return "Invalid video: \(message)"
        case .processingFailed(let message):
            return "Processing failed: \(message)"
        }
    }
}

/// Similarity transform:  x' = a*x - b*y + tx,  y' = b*x + a*y + ty
struct SimilarityTransform {
    var a: CGFloat
    var b: CGFloat
    var tx: CGFloat
    var ty: CGFloat

    func apply(_ p: CGPoint) -> CGPoint {
        CGPoint(x: a * p.x - b * p.y + tx, y: b * p.x + a * p.y + ty)
    }

    var inverse: SimilarityTransform {
        let denom = a * a + b * b
        let ia = a / denom
        let ib = -b / denom
        return SimilarityTransform(
            a: ia, b: ib,
            tx: -(ia * tx - ib * ty),
            ty: -(ib * tx + ia * ty)
        )
    }

    /// Least-squares similarity transform mapping `src` points onto `dst` points.
    static func estimate(src: [CGPoint], dst: [CGPoint]) -> SimilarityTransform {
        precondition(src.count == dst.count && !src.isEmpty)
        let n = CGFloat(src.count)
        let cs = CGPoint(x: src.reduce(0) { $0 + $1.x } / n,
                         y: src.reduce(0) { $0 + $1.y } / n)
        let cd = CGPoint(x: dst.reduce(0) { $0 + $1.x } / n,
                         y: dst.reduce(0) { $0 + $1.y } / n)
        var denom: CGFloat = 0
        var numA: CGFloat = 0
        var numB: CGFloat = 0
        for i in src.indices {
            let dx = src[i].x - cs.x, dy = src[i].y - cs.y
            let du = dst[i].x - cd.x, dv = dst[i].y - cd.y
            denom += dx * dx + dy * dy
            numA += dx * du + dy * dv
            numB += dx * dv - dy * du
        }
        let a = denom == 0 ? 1 : numA / denom
        let b = denom == 0 ? 0 : numB / denom
        return SimilarityTransform(
            a: a, b: b,
            tx: cd.x - (a * cs.x - b * cs.y),
            ty: cd.y - (b * cs.x + a * cs.y)
        )
    }
}

final class FacePipeline {
    /// ArcFace 112x112 five-point reference template (insightface `arcface_dst`).
    static let arcFaceTemplate112: [CGPoint] = [
        CGPoint(x: 38.2946, y: 51.6963),
        CGPoint(x: 73.5318, y: 51.5014),
        CGPoint(x: 56.0252, y: 71.7366),
        CGPoint(x: 41.5493, y: 92.3655),
        CGPoint(x: 70.7299, y: 92.2041),
    ]

    private let scrfd: MLModel?
    private let arcFace: MLModel?
    private let inswapper: MLModel?

    /// Highest SCRFD score seen across all detection attempts, shown in
    /// the no-face error so a screenshot tells us how close it got.
    private(set) var lastBestScore: Float = 0

    /// True when inswapper_128 is absent: the aligned source face is pasted
    /// onto the target instead of running the swap network, so the app
    /// still builds and runs end to end.
    var isAlignOnlyMode: Bool { inswapper == nil }

    init() {
        scrfd = Self.loadModel(named: "SCRFD")
        arcFace = Self.loadModel(named: "ArcFace")
        inswapper = Self.loadModel(named: "inswapper_128")
    }

    private static func loadModel(named name: String) -> MLModel? {
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
            return nil
        }
        let config = MLModelConfiguration()
        config.computeUnits = .all
        return try? MLModel(contentsOf: url, configuration: config)
    }

    // MARK: - Public entry point

    func processVideo(source: UIImage,
                      videoURL: URL,
                      progress: @escaping (Double) -> Void) async throws -> URL {
        guard let sourceBuffer = Self.pixelBuffer(from: source) else {
            throw PipelineError.noFaceInSource("could not read the photo pixels")
        }
        lastBestScore = 0
        guard let sourceFace = try detectWithFallbacks(frame: sourceBuffer)
            .max(by: { $0.bbox.width * $0.bbox.height < $1.bbox.width * $1.bbox.height }) else {
            throw PipelineError.noFaceInSource(
                "best score \(String(format: "%.3f", lastBestScore)), photo \(CVPixelBufferGetWidth(sourceBuffer))x\(CVPixelBufferGetHeight(sourceBuffer))")
        }
        let sourceAligned128 = align(frame: sourceBuffer, keypoints: sourceFace.keypoints, size: 128)
        var sourceEmbedding: [Float]? = nil
        if inswapper != nil {
            sourceEmbedding = try embedding(forAligned112: align(frame: sourceBuffer,
                                                                 keypoints: sourceFace.keypoints,
                                                                 size: 112))
        }

        let asset = AVURLAsset(url: videoURL)
        let tracks = try await asset.load(.tracks)
        guard let videoTrack = tracks.first(where: { $0.mediaType == .video }) else {
            throw PipelineError.invalidVideo("no video track")
        }
        let duration = try await asset.load(.duration)
        let naturalSize = try await videoTrack.load(.naturalSize)
        let preferredTransform = try await videoTrack.load(.preferredTransform)
        let nominalFrameRate = try await videoTrack.load(.nominalFrameRate)
        let fps = nominalFrameRate > 0 ? Double(nominalFrameRate) : 30
        let totalFrames = max(1, Int(duration.seconds * fps))
        let width = Int(naturalSize.width)
        let height = Int(naturalSize.height)
        guard width > 0, height > 0 else {
            throw PipelineError.invalidVideo("zero-size video track")
        }

        let reader = try AVAssetReader(asset: asset)
        let readerOutput = AVAssetReaderTrackOutput(
            track: videoTrack,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        )
        readerOutput.alwaysCopiesSampleData = false
        guard reader.canAdd(readerOutput) else {
            throw PipelineError.invalidVideo("cannot read video track")
        }
        reader.add(readerOutput)

        let outputURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("faceswap-\(UUID().uuidString).mp4")
        let writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)
        let writerInput = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: max(1_000_000, width * height * 4),
                AVVideoExpectedSourceFrameRateKey: Int(fps.rounded()),
                AVVideoMaxKeyFrameIntervalKey: Int(fps.rounded()),
            ],
        ])
        writerInput.expectsMediaDataInRealTime = false
        writerInput.transform = preferredTransform
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: writerInput,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height,
            ]
        )
        guard writer.canAdd(writerInput) else {
            throw PipelineError.processingFailed("cannot create video writer")
        }
        writer.add(writerInput)

        guard reader.startReading() else {
            throw PipelineError.processingFailed(reader.error?.localizedDescription ?? "reader failed to start")
        }
        guard writer.startWriting() else {
            throw PipelineError.processingFailed(writer.error?.localizedDescription ?? "writer failed to start")
        }
        writer.startSession(atSourceTime: .zero)

        var frameIndex = 0
        while let sample = readerOutput.copyNextSampleBuffer() {
            guard let frame = CMSampleBufferGetImageBuffer(sample) else { continue }
            let presentationTime = CMSampleBufferGetPresentationTimeStamp(sample)
            let processed = try processFrame(frame,
                                             sourceAligned128: sourceAligned128,
                                             sourceEmbedding: sourceEmbedding)
            while !writerInput.isReadyForMoreMediaData {
                if writer.status == .failed {
                    throw PipelineError.processingFailed(writer.error?.localizedDescription ?? "writer failed")
                }
                Thread.sleep(forTimeInterval: 0.005)
            }
            if !adaptor.append(processed, withPresentationTime: presentationTime) {
                throw PipelineError.processingFailed(writer.error?.localizedDescription ?? "failed to append frame")
            }
            frameIndex += 1
            progress(min(1, Double(frameIndex) / Double(totalFrames)))
        }
        if reader.status == .failed {
            throw PipelineError.processingFailed(reader.error?.localizedDescription ?? "reader failed")
        }

        writerInput.markAsFinished()
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            writer.finishWriting { continuation.resume() }
        }
        guard writer.status == .completed else {
            throw PipelineError.processingFailed(writer.error?.localizedDescription ?? "writer did not complete")
        }
        progress(1)
        return outputURL
    }

    private func processFrame(_ frame: CVPixelBuffer,
                              sourceAligned128: CVPixelBuffer,
                              sourceEmbedding: [Float]?) throws -> CVPixelBuffer {
        let faces = try detectWithFallbacks(frame: frame)
        guard let face = faces.max(by: { $0.bbox.width * $0.bbox.height < $1.bbox.width * $1.bbox.height }) else {
            return frame // 0 faces: copy frame unchanged
        }
        let transform = Self.alignmentTransform(keypoints: face.keypoints, size: 128)
        let swapped: CVPixelBuffer
        if let sourceEmbedding {
            let alignedTarget = align(frame: frame, keypoints: face.keypoints, size: 128)
            swapped = try swap(aligned: alignedTarget, sourceEmbedding: sourceEmbedding)
        } else {
            swapped = sourceAligned128 // align-only fallback
        }
        return paste(swapped: swapped, into: frame, transform: transform)
    }

    // MARK: - Detection (SCRFD, 640x640 letterboxed)

    /// Detection with fallbacks for faces that fill the whole frame.
    /// SCRFD often misses a face with no margin around it (Eli's source
    /// photo is all face), so when the plain pass finds nothing, retry
    /// with the image shrunk into a padded canvas at progressively lower
    /// score thresholds, mapping results back to frame coordinates.
    func detectWithFallbacks(frame: CVPixelBuffer) throws -> [FaceDetection] {
        let direct = try detect(frame: frame)
        if !direct.isEmpty { return direct }

        let padded = try paddedDetect(frame: frame)
        if !padded.isEmpty { return padded }

        // Rotated retries: a sideways or upside-down photo (EXIF
        // orientation lost somewhere, or the photo itself is rotated)
        // is invisible to SCRFD at any padding.
        let width = CGFloat(CVPixelBufferGetWidth(frame))
        let height = CGFloat(CVPixelBufferGetHeight(frame))
        let rotations: [(transform: SimilarityTransform, canvasW: Int, canvasH: Int)] = [
            // 90 degrees clockwise: (x, y) -> (height - y, x)
            (SimilarityTransform(a: 0, b: 1, tx: height, ty: 0),
             Int(height), Int(width)),
            // 180 degrees: (x, y) -> (width - x, height - y)
            (SimilarityTransform(a: -1, b: 0, tx: width, ty: height),
             Int(width), Int(height)),
            // 270 degrees clockwise: (x, y) -> (y, width - x)
            (SimilarityTransform(a: 0, b: -1, tx: 0, ty: width),
             Int(height), Int(width)),
        ]
        for rotation in rotations {
            let canvas = Self.warp(source: frame, transform: rotation.transform,
                                   width: rotation.canvasW, height: rotation.canvasH)
            var found = try detect(frame: canvas, threshold: 0.4)
            if found.isEmpty {
                found = try paddedDetect(frame: canvas)
            }
            if !found.isEmpty {
                return Self.mapBack(found, through: rotation.transform.inverse)
            }
        }
        return []
    }

    /// Shrink-into-padded-canvas retries at lower thresholds.
    private func paddedDetect(frame: CVPixelBuffer) throws -> [FaceDetection] {
        let width = CVPixelBufferGetWidth(frame)
        let height = CVPixelBufferGetHeight(frame)
        for (scale, threshold) in [(CGFloat(0.55), Float(0.4)),
                                   (CGFloat(0.4), Float(0.3)),
                                   (CGFloat(0.7), Float(0.2)),
                                   (CGFloat(0.5), Float(0.1))] {
            let transform = SimilarityTransform(
                a: scale, b: 0,
                tx: (CGFloat(width) - CGFloat(width) * scale) / 2,
                ty: (CGFloat(height) - CGFloat(height) * scale) / 2)
            let canvas = Self.warp(source: frame, transform: transform,
                                   width: width, height: height)
            let found = try detect(frame: canvas, threshold: threshold)
            if !found.isEmpty {
                return Self.mapBack(found, through: transform.inverse)
            }
        }
        return []
    }

    /// Map detections from a transformed canvas back to frame coordinates.
    private static func mapBack(_ faces: [FaceDetection],
                                through inverse: SimilarityTransform) -> [FaceDetection] {
        faces.map { face in
            let corners = [
                CGPoint(x: face.bbox.minX, y: face.bbox.minY),
                CGPoint(x: face.bbox.maxX, y: face.bbox.minY),
                CGPoint(x: face.bbox.minX, y: face.bbox.maxY),
                CGPoint(x: face.bbox.maxX, y: face.bbox.maxY),
            ].map { inverse.apply($0) }
            let minX = corners.map(\.x).min() ?? 0
            let maxX = corners.map(\.x).max() ?? 0
            let minY = corners.map(\.y).min() ?? 0
            let maxY = corners.map(\.y).max() ?? 0
            return FaceDetection(
                bbox: CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY),
                keypoints: face.keypoints.map { inverse.apply($0) },
                score: face.score)
        }
    }

    func detect(frame: CVPixelBuffer, threshold: Float = 0.5) throws -> [FaceDetection] {
        guard let scrfd else { throw PipelineError.modelMissing("SCRFD.mlmodelc") }
        let inputSize = 640
        let frameW = CGFloat(CVPixelBufferGetWidth(frame))
        let frameH = CGFloat(CVPixelBufferGetHeight(frame))
        let scale = min(CGFloat(inputSize) / frameW, CGFloat(inputSize) / frameH)
        let padX = (CGFloat(inputSize) - frameW * scale) / 2
        let padY = (CGFloat(inputSize) - frameH * scale) / 2
        let letterbox = SimilarityTransform(a: scale, b: 0, tx: padX, ty: padY)
        let resized = Self.warp(source: frame, transform: letterbox, width: inputSize, height: inputSize)

        let input = try Self.multiArray(from: resized) { (Float($0) - 127.5) / 128.0 }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["input": MLFeatureValue(multiArray: input)])
        let output = try scrfd.prediction(from: provider)
        guard let scoreArray = output.featureValue(for: "score")?.multiArrayValue,
              let bboxArray = output.featureValue(for: "bbox")?.multiArrayValue,
              let kpsArray = output.featureValue(for: "kps")?.multiArrayValue else {
            throw PipelineError.processingFailed("SCRFD outputs must be named score, bbox, kps")
        }
        let scores = Self.values(of: scoreArray)
        let bboxes = Self.values(of: bboxArray)
        let kps = Self.values(of: kpsArray)
        if let best = scores.max(), best > lastBestScore {
            lastBestScore = best
        }

        // Anchor layout for a 640 input: strides 8/16/32, 2 anchors per cell,
        // concatenated in that order by Tools/convert_models.py.
        var anchors: [(center: CGPoint, stride: CGFloat)] = []
        for stride in [8, 16, 32] {
            let cells = inputSize / stride
            for y in 0..<cells {
                for x in 0..<cells {
                    for _ in 0..<2 {
                        anchors.append((CGPoint(x: CGFloat(x * stride), y: CGFloat(y * stride)),
                                        CGFloat(stride)))
                    }
                }
            }
        }
        guard scores.count >= anchors.count,
              bboxes.count >= anchors.count * 4,
              kps.count >= anchors.count * 10 else {
            throw PipelineError.processingFailed(
                "SCRFD output shapes do not match the 640x640 anchor layout (score \(scores.count), bbox \(bboxes.count), kps \(kps.count))")
        }

        func unletterbox(_ p: CGPoint) -> CGPoint {
            CGPoint(x: (p.x - padX) / scale, y: (p.y - padY) / scale)
        }

        var detections: [FaceDetection] = []
        for i in anchors.indices where scores[i] >= threshold {
            let (center, stride) = anchors[i]
            let x1 = center.x - CGFloat(bboxes[i * 4 + 0]) * stride
            let y1 = center.y - CGFloat(bboxes[i * 4 + 1]) * stride
            let x2 = center.x + CGFloat(bboxes[i * 4 + 2]) * stride
            let y2 = center.y + CGFloat(bboxes[i * 4 + 3]) * stride
            let topLeft = unletterbox(CGPoint(x: x1, y: y1))
            let bottomRight = unletterbox(CGPoint(x: x2, y: y2))
            var points: [CGPoint] = []
            for k in 0..<5 {
                points.append(unletterbox(CGPoint(
                    x: center.x + CGFloat(kps[i * 10 + k * 2]) * stride,
                    y: center.y + CGFloat(kps[i * 10 + k * 2 + 1]) * stride)))
            }
            detections.append(FaceDetection(
                bbox: CGRect(x: topLeft.x, y: topLeft.y,
                             width: bottomRight.x - topLeft.x,
                             height: bottomRight.y - topLeft.y),
                keypoints: points,
                score: scores[i]))
        }
        return Self.nonMaxSuppression(detections, iouThreshold: 0.4)
    }

    private static func nonMaxSuppression(_ detections: [FaceDetection], iouThreshold: CGFloat) -> [FaceDetection] {
        var kept: [FaceDetection] = []
        for candidate in detections.sorted(by: { $0.score > $1.score }) {
            let suppressed = kept.contains { other in
                let inter = candidate.bbox.intersection(other.bbox)
                guard !inter.isNull, inter.width > 0, inter.height > 0 else { return false }
                let union = candidate.bbox.width * candidate.bbox.height
                    + other.bbox.width * other.bbox.height
                    - inter.width * inter.height
                return union > 0 && (inter.width * inter.height) / union > iouThreshold
            }
            if !suppressed { kept.append(candidate) }
        }
        return kept
    }

    // MARK: - Alignment

    static func alignmentTransform(keypoints: [CGPoint], size: Int) -> SimilarityTransform {
        let scale = CGFloat(size) / 112.0
        let template = arcFaceTemplate112.map { CGPoint(x: $0.x * scale, y: $0.y * scale) }
        return SimilarityTransform.estimate(src: keypoints, dst: template)
    }

    func align(frame: CVPixelBuffer, keypoints: [CGPoint], size: Int) -> CVPixelBuffer {
        Self.warp(source: frame,
                  transform: Self.alignmentTransform(keypoints: keypoints, size: size),
                  width: size, height: size)
    }

    // MARK: - ArcFace embedding

    func embedding(forAligned112 aligned: CVPixelBuffer) throws -> [Float] {
        guard let arcFace else { throw PipelineError.modelMissing("ArcFace.mlmodelc") }
        let input = try Self.multiArray(from: aligned) { (Float($0) - 127.5) / 127.5 }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["input": MLFeatureValue(multiArray: input)])
        let output = try arcFace.prediction(from: provider)
        guard let array = output.featureValue(for: "embedding")?.multiArrayValue else {
            throw PipelineError.processingFailed("ArcFace output must be named embedding")
        }
        var values = Self.values(of: array)
        guard values.count == 512 else {
            throw PipelineError.processingFailed("ArcFace embedding must be 512-d, got \(values.count)")
        }
        let norm = sqrt(values.reduce(Float(0)) { $0 + $1 * $1 })
        if norm > 0 { values = values.map { $0 / norm } }
        return values
    }

    // MARK: - inswapper_128

    func swap(aligned: CVPixelBuffer, sourceEmbedding: [Float]) throws -> CVPixelBuffer {
        guard let inswapper else { throw PipelineError.modelMissing("inswapper_128.mlmodelc") }
        let target = try Self.multiArray(from: aligned) { Float($0) / 255.0 }
        let source = try MLMultiArray(shape: [1, 512], dataType: .float32)
        for (i, value) in sourceEmbedding.enumerated() { source[i] = NSNumber(value: value) }
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "target": MLFeatureValue(multiArray: target),
            "source": MLFeatureValue(multiArray: source),
        ])
        let output = try inswapper.prediction(from: provider)
        guard let array = output.featureValue(for: "output")?.multiArrayValue else {
            throw PipelineError.processingFailed("inswapper_128 output must be named output")
        }
        return Self.pixelBuffer(fromPlanarRGB: Self.values(of: array), size: 128)
    }

    // MARK: - Paste back with feathered elliptical mask

    func paste(swapped: CVPixelBuffer, into frame: CVPixelBuffer, transform: SimilarityTransform) -> CVPixelBuffer {
        let width = CVPixelBufferGetWidth(frame)
        let height = CVPixelBufferGetHeight(frame)
        let result = Self.copy(of: frame)
        let inverse = transform.inverse
        let size = CGFloat(CVPixelBufferGetWidth(swapped))

        let corners = [CGPoint(x: 0, y: 0), CGPoint(x: size, y: 0),
                       CGPoint(x: 0, y: size), CGPoint(x: size, y: size)]
            .map { inverse.apply($0) }
        let minX = max(0, Int(floor(corners.map(\.x).min() ?? 0)))
        let maxX = min(width - 1, Int(ceil(corners.map(\.x).max() ?? 0)))
        let minY = max(0, Int(floor(corners.map(\.y).min() ?? 0)))
        let maxY = min(height - 1, Int(ceil(corners.map(\.y).max() ?? 0)))
        guard minX <= maxX, minY <= maxY else { return result }

        CVPixelBufferLockBaseAddress(result, [])
        CVPixelBufferLockBaseAddress(swapped, .readOnly)
        defer {
            CVPixelBufferUnlockBaseAddress(swapped, .readOnly)
            CVPixelBufferUnlockBaseAddress(result, [])
        }
        guard let dstBase = CVPixelBufferGetBaseAddress(result),
              let srcBase = CVPixelBufferGetBaseAddress(swapped) else { return result }
        let dstStride = CVPixelBufferGetBytesPerRow(result)
        let srcStride = CVPixelBufferGetBytesPerRow(swapped)
        let srcW = CVPixelBufferGetWidth(swapped)
        let srcH = CVPixelBufferGetHeight(swapped)

        // Ellipse in aligned space; alpha feathers to 0 at its edge.
        let center = size / 2
        let radiusX = size * 0.42
        let radiusY = size * 0.48
        let feather: CGFloat = 0.22

        for y in minY...maxY {
            let dstRow = dstBase.advanced(by: y * dstStride).assumingMemoryBound(to: UInt8.self)
            for x in minX...maxX {
                let p = transform.apply(CGPoint(x: CGFloat(x), y: CGFloat(y)))
                guard p.x >= 0, p.y >= 0, p.x < size, p.y < size else { continue }
                let nx = (p.x - center) / radiusX
                let ny = (p.y - center) / radiusY
                let r = sqrt(nx * nx + ny * ny)
                guard r < 1 else { continue }
                let alpha = min(1, max(0, (1 - r) / feather))
                let sample = Self.bilinear(base: srcBase, stride: srcStride,
                                           width: srcW, height: srcH, x: p.x, y: p.y)
                let offset = x * 4
                for channel in 0..<3 {
                    let original = CGFloat(dstRow[offset + channel])
                    dstRow[offset + channel] = UInt8(min(255, max(0,
                        sample[channel] * alpha + original * (1 - alpha))))
                }
                dstRow[offset + 3] = 255
            }
        }
        return result
    }

    // MARK: - Pixel buffer helpers (BGRA everywhere)

    static func makePixelBuffer(width: Int, height: Int) -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let attributes: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
        ]
        CVPixelBufferCreate(kCFAllocatorDefault, width, height,
                            kCVPixelFormatType_32BGRA, attributes as CFDictionary, &buffer)
        return buffer!
    }

    static func copy(of source: CVPixelBuffer) -> CVPixelBuffer {
        let width = CVPixelBufferGetWidth(source)
        let height = CVPixelBufferGetHeight(source)
        let result = makePixelBuffer(width: width, height: height)
        CVPixelBufferLockBaseAddress(source, .readOnly)
        CVPixelBufferLockBaseAddress(result, [])
        defer {
            CVPixelBufferUnlockBaseAddress(result, [])
            CVPixelBufferUnlockBaseAddress(source, .readOnly)
        }
        guard let src = CVPixelBufferGetBaseAddress(source),
              let dst = CVPixelBufferGetBaseAddress(result) else { return result }
        let srcStride = CVPixelBufferGetBytesPerRow(source)
        let dstStride = CVPixelBufferGetBytesPerRow(result)
        for y in 0..<height {
            memcpy(dst.advanced(by: y * dstStride),
                   src.advanced(by: y * srcStride),
                   min(srcStride, dstStride))
        }
        return result
    }

    static func pixelBuffer(from image: UIImage) -> CVPixelBuffer? {
        guard let cgImage = image.cgImage else { return nil }
        // Bake EXIF orientation into the pixels so keypoints match the image.
        let oriented: CGImage
        if image.imageOrientation == .up {
            oriented = cgImage
        } else {
            let format = UIGraphicsImageRendererFormat()
            format.scale = 1
            let renderer = UIGraphicsImageRenderer(size: image.size, format: format)
            let flattened = renderer.image { _ in image.draw(in: CGRect(origin: .zero, size: image.size)) }
            guard let flattenedCG = flattened.cgImage else { return nil }
            oriented = flattenedCG
        }
        let width = oriented.width
        let height = oriented.height
        let buffer = makePixelBuffer(width: width, height: height)
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer),
              let context = CGContext(
                data: base, width: width, height: height,
                bitsPerComponent: 8,
                bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                    | CGBitmapInfo.byteOrder32Little.rawValue) else { return nil }
        context.draw(oriented, in: CGRect(x: 0, y: 0, width: width, height: height))
        return buffer
    }

    /// Warp `source` into a new buffer; `transform` maps source points to destination points.
    static func warp(source: CVPixelBuffer, transform: SimilarityTransform, width: Int, height: Int) -> CVPixelBuffer {
        let result = makePixelBuffer(width: width, height: height)
        let inverse = transform.inverse
        CVPixelBufferLockBaseAddress(source, .readOnly)
        CVPixelBufferLockBaseAddress(result, [])
        defer {
            CVPixelBufferUnlockBaseAddress(result, [])
            CVPixelBufferUnlockBaseAddress(source, .readOnly)
        }
        guard let srcBase = CVPixelBufferGetBaseAddress(source),
              let dstBase = CVPixelBufferGetBaseAddress(result) else { return result }
        let srcStride = CVPixelBufferGetBytesPerRow(source)
        let dstStride = CVPixelBufferGetBytesPerRow(result)
        let srcW = CVPixelBufferGetWidth(source)
        let srcH = CVPixelBufferGetHeight(source)
        for y in 0..<height {
            let dstRow = dstBase.advanced(by: y * dstStride).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width {
                let p = inverse.apply(CGPoint(x: CGFloat(x), y: CGFloat(y)))
                let offset = x * 4
                if p.x < 0 || p.y < 0 || p.x > CGFloat(srcW - 1) || p.y > CGFloat(srcH - 1) {
                    dstRow[offset] = 0; dstRow[offset + 1] = 0
                    dstRow[offset + 2] = 0; dstRow[offset + 3] = 255
                } else {
                    let sample = bilinear(base: srcBase, stride: srcStride,
                                          width: srcW, height: srcH, x: p.x, y: p.y)
                    dstRow[offset] = UInt8(min(255, max(0, sample[0])))
                    dstRow[offset + 1] = UInt8(min(255, max(0, sample[1])))
                    dstRow[offset + 2] = UInt8(min(255, max(0, sample[2])))
                    dstRow[offset + 3] = 255
                }
            }
        }
        return result
    }

    /// Bilinear sample, returns [B, G, R] as 0...255 floats.
    static func bilinear(base: UnsafeMutableRawPointer, stride: Int,
                         width: Int, height: Int, x: CGFloat, y: CGFloat) -> [CGFloat] {
        let x0 = max(0, min(width - 1, Int(floor(x))))
        let y0 = max(0, min(height - 1, Int(floor(y))))
        let x1 = min(width - 1, x0 + 1)
        let y1 = min(height - 1, y0 + 1)
        let fx = min(1, max(0, x - CGFloat(x0)))
        let fy = min(1, max(0, y - CGFloat(y0)))
        func pixel(_ px: Int, _ py: Int, _ channel: Int) -> CGFloat {
            CGFloat(base.advanced(by: py * stride + px * 4 + channel)
                .assumingMemoryBound(to: UInt8.self).pointee)
        }
        return (0..<3).map { channel in
            let top = pixel(x0, y0, channel) * (1 - fx) + pixel(x1, y0, channel) * fx
            let bottom = pixel(x0, y1, channel) * (1 - fx) + pixel(x1, y1, channel) * fx
            return top * (1 - fy) + bottom * fy
        }
    }

    /// BGRA buffer -> NCHW RGB MLMultiArray, applying `normalize` per byte.
    static func multiArray(from buffer: CVPixelBuffer,
                           normalize: (UInt8) -> Float) throws -> MLMultiArray {
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let array = try MLMultiArray(shape: [1, 3, NSNumber(value: height), NSNumber(value: width)],
                                     dataType: .float32)
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else {
            throw PipelineError.processingFailed("could not read pixel buffer")
        }
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        // Respect MLMultiArray strides: storage is not guaranteed to be
        // tightly packed, and writing as if it were scrambles the input.
        let strides = array.strides.map { $0.intValue }
        let channelStride = strides.count > 1 ? strides[1] : width * height
        let rowStride = strides.count > 2 ? strides[2] : width
        let colStride = strides.count > 3 ? strides[3] : 1
        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        for y in 0..<height {
            let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width {
                let offset = x * 4
                let index = y * rowStride + x * colStride
                pointer[index] = normalize(row[offset + 2])                        // R
                pointer[channelStride + index] = normalize(row[offset + 1])        // G
                pointer[2 * channelStride + index] = normalize(row[offset])        // B
            }
        }
        return array
    }

    /// Planar RGB floats (0...1, or 0...255 if the converted model emits that) -> BGRA buffer.
    static func pixelBuffer(fromPlanarRGB values: [Float], size: Int) -> CVPixelBuffer {
        let buffer = makePixelBuffer(width: size, height: size)
        let plane = size * size
        let scale: Float = (values.max() ?? 0) > 1.5 ? 1 : 255
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return buffer }
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        for y in 0..<size {
            let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
            for x in 0..<size {
                let index = y * size + x
                let offset = x * 4
                func byte(_ channel: Int) -> UInt8 {
                    let v = values.indices.contains(channel * plane + index)
                        ? values[channel * plane + index] * scale : 0
                    return UInt8(min(255, max(0, v)))
                }
                row[offset] = byte(2)     // B
                row[offset + 1] = byte(1) // G
                row[offset + 2] = byte(0) // R
                row[offset + 3] = 255
            }
        }
        return buffer
    }

    /// Flatten an MLMultiArray to [Float] in logical row-major order,
    /// handling float16 outputs from float16-quantized models and
    /// respecting the array's strides (storage may be padded, so reading
    /// it as tightly packed would scramble scores/bboxes/keypoints).
    static func values(of array: MLMultiArray) -> [Float] {
        let shape = array.shape.map { $0.intValue }
        let strides = array.strides.map { $0.intValue }
        guard shape.count == strides.count, !shape.isEmpty else {
            return (0..<array.count).map { array[$0].floatValue }
        }
        // Storage offset for each logical (row-major) index.
        var offsets: [Int] = []
        offsets.reserveCapacity(array.count)
        var indices = [Int](repeating: 0, count: shape.count)
        for _ in 0..<array.count {
            var offset = 0
            for axis in shape.indices {
                offset += indices[axis] * strides[axis]
            }
            offsets.append(offset)
            var axis = shape.count - 1
            while axis >= 0 {
                indices[axis] += 1
                if indices[axis] < shape[axis] { break }
                indices[axis] = 0
                axis -= 1
            }
        }
        switch array.dataType {
        case .float32:
            let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
            return offsets.map { pointer[$0] }
        case .float16:
            let pointer = array.dataPointer.assumingMemoryBound(to: Float16.self)
            return offsets.map { Float(pointer[$0]) }
        case .double:
            let pointer = array.dataPointer.assumingMemoryBound(to: Double.self)
            return offsets.map { Float(pointer[$0]) }
        default:
            return (0..<array.count).map { array[$0].floatValue }
        }
    }
}
