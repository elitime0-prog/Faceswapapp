import AVFoundation
import CoreML
import CoreVideo
import Foundation
import UIKit
import Vision

struct FaceDetection {
    let bbox: CGRect
    let keypoints: [CGPoint] // left eye, right eye, nose, left mouth, right mouth
    let score: Float
    var method: String = "SCRFD"
}

/// General affine transform: x' = a*x + c*y + tx, y' = b*x + d*y + ty.
/// Used to bake a video track's preferredTransform into its frames so
/// detection always sees the video the way it will be displayed.
struct AffineTransform {
    var a: CGFloat
    var b: CGFloat
    var c: CGFloat
    var d: CGFloat
    var tx: CGFloat
    var ty: CGFloat

    var inverse: AffineTransform {
        let determinant = a * d - b * c
        guard abs(determinant) > 0.000001 else {
            return AffineTransform(a: 1, b: 0, c: 0, d: 1, tx: 0, ty: 0)
        }
        let ia = d / determinant
        let ib = -b / determinant
        let ic = -c / determinant
        let id = a / determinant
        return AffineTransform(
            a: ia, b: ib, c: ic, d: id,
            tx: -(ia * tx + ic * ty),
            ty: -(ib * tx + id * ty))
    }

    func apply(_ point: CGPoint) -> CGPoint {
        CGPoint(x: a * point.x + c * point.y + tx,
                y: b * point.x + d * point.y + ty)
    }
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
        // Build 22: mouth corners get low weight. They really move
        // when talking/eating, and at full weight in the fit the
        // warp scale breathed -1.5% to -3.7% with mouth opening —
        // the crop zoom pulsed and the face phased blurry. Eyes and
        // nose are rigid; let them set scale/rotation.
        let weights: [CGFloat] = src.count == 5 ? [1, 1, 1, 0.3, 0.3]
            : Array(repeating: 1, count: src.count)
        let weightSum = weights.reduce(0, +)
        var cs = CGPoint.zero
        var cd = CGPoint.zero
        for i in src.indices {
            cs.x += src[i].x * weights[i]; cs.y += src[i].y * weights[i]
            cd.x += dst[i].x * weights[i]; cd.y += dst[i].y * weights[i]
        }
        cs.x /= weightSum; cs.y /= weightSum
        cd.x /= weightSum; cd.y /= weightSum
        var denom: CGFloat = 0
        var numA: CGFloat = 0
        var numB: CGFloat = 0
        for i in src.indices {
            let dx = src[i].x - cs.x, dy = src[i].y - cs.y
            let du = dst[i].x - cd.x, dv = dst[i].y - cd.y
            denom += weights[i] * (dx * dx + dy * dy)
            numA += weights[i] * (dx * du + dy * dv)
            numB += weights[i] * (dx * dv - dy * du)
        }
        let usable = denom > 0.0001 && denom.isFinite
        let a = usable ? numA / denom : 1
        let b = usable ? numB / denom : 0
        return SimilarityTransform(
            a: a, b: b,
            tx: cd.x - (a * cs.x - b * cs.y),
            ty: cd.y - (b * cs.x + a * cs.y)
        )
    }
}

/// One-Euro filter (Casiez et al.): smooths landmark jitter when the
/// face is still but relaxes as it moves, so tracking neither swims
/// nor lags behind fast motion the way plain EMA smoothing did.
struct OneEuroFilter {
    // Build 20 retune (simulation sweep, build20_temporal_sim.py):
    // build 18 (beta 0.02) lagged 3.3px at 10px/frame (blur);
    // build 19 (beta 0.08) cut lag to 0.5px but still-face jitter
    // rose 0.66 -> 0.86px (sigma 1.5) / 1.49 -> 2.01 (sigma 3,
    // motion-blurred detection) and a single +25px detection outlier
    // moved the paste 21px (glitch). beta 0.05 / minCutoff 0.8 /
    // derivativeCutoff 2.0 with capped prediction + innovation
    // clamping (in oneEuroSmoothed) keeps lag ~0.95px at 10px/frame
    // with jitter 0.72/1.72 and outlier peak ~7px: responsive
    // without swimming. HRFFA 68-point landmarks (build 20) also
    // feed this filter far steadier points than detector 5pt.
    var minCutoff: Double = 0.8
    var beta: Double = 0.05
    var derivativeCutoff: Double = 2.0
    private var previousValue: Double?
    private var previousDerivative: Double = 0

    mutating func reset() {
        previousValue = nil
        previousDerivative = 0
    }

    /// After a detection gap the stored derivative is stale; zeroing
    /// it prevents a cutoff spike (snap) on reacquire.
    mutating func resetDerivative() {
        previousDerivative = 0
    }

    mutating func filter(_ value: Double, dt: Double = 1.0 / 30.0) -> Double {
        guard let previous = previousValue else {
            previousValue = value
            return value
        }
        let derivative = (value - previous) / max(dt, 0.001)
        let derivativeAlpha = Self.alpha(cutoff: derivativeCutoff, dt: dt)
        let smoothedDerivative = derivativeAlpha * derivative
            + (1 - derivativeAlpha) * previousDerivative
        previousDerivative = smoothedDerivative
        let cutoff = minCutoff + beta * abs(smoothedDerivative)
        let alpha = Self.alpha(cutoff: cutoff, dt: dt)
        let result = alpha * value + (1 - alpha) * previous
        previousValue = result
        // Mild velocity prediction compensates the remaining lag,
        // capped at 2px so a derivative spike cannot throw the
        // paste past the face (build 19 uncapped prediction led
        // by 3.7px at 20px/frame in simulation).
        let prediction = min(2.0, max(-2.0, smoothedDerivative * dt * 0.12))
        return result + prediction
    }

    private static func alpha(cutoff: Double, dt: Double) -> Double {
        let tau = 1.0 / (2.0 * Double.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)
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

    /// arcface_128 five-point template (normalized), the alignment
    /// HyperSwap/GPEN/XSeg were trained with. Different from scaling
    /// the 112 template: the face sits smaller in the crop with more
    /// forehead/chin margin.
    static let arcFace128TemplateNormalized: [CGPoint] = [
        CGPoint(x: 0.36167656, y: 0.40387734),
        CGPoint(x: 0.63696719, y: 0.40235469),
        CGPoint(x: 0.50019687, y: 0.56044219),
        CGPoint(x: 0.38710391, y: 0.72160547),
        CGPoint(x: 0.61507734, y: 0.72034453),
    ]

    /// SCRFD is loaded only if Apple Vision fails: Vision found Eli's
    /// face on build 12, so the backup detector's weights should not
    /// sit in memory next to the swap network for the whole run.
    private var scrfdStorage: MLModel??
    private var scrfd: MLModel? {
        if let cached = scrfdStorage { return cached }
        let loaded = Self.loadModel(named: "SCRFD", computeUnits: .cpuOnly)
        scrfdStorage = .some(loaded)
        return loaded
    }
    private var arcFace: MLModel?
    // Build 17 engines, all lazy: HyperSwap 1b native 256 is primary,
    // XSeg occlusion + GPEN enhancer support it, inswapper_128 pixel
    // boost stays as fallback if HyperSwap is missing or fails. Only
    // the models a run actually uses get loaded into memory.
    private var hyperswapStorage: MLModel??
    private var hyperswap: MLModel? {
        if let cached = hyperswapStorage { return cached }
        let loaded = Self.loadModel(named: "hyperswap_1b_256", computeUnits: .all)
        hyperswapStorage = .some(loaded)
        return loaded
    }
    private var xsegStorage: MLModel??
    private var xseg: MLModel? {
        if let cached = xsegStorage { return cached }
        let loaded = Self.loadModel(named: "xseg_3", computeUnits: .all)
        xsegStorage = .some(loaded)
        return loaded
    }
    private var gpenStorage: MLModel??
    private var gpen: MLModel? {
        if let cached = gpenStorage { return cached }
        let loaded = Self.loadModel(named: "gpen_bfr_256", computeUnits: .all)
        gpenStorage = .some(loaded)
        return loaded
    }
    private var inswapperStorage: MLModel??
    private var inswapper: MLModel? {
        if let cached = inswapperStorage { return cached }
        let loaded = Self.loadModel(named: "inswapper_128", computeUnits: .all)
        inswapperStorage = .some(loaded)
        return loaded
    }
    private var hrffaStorage: MLModel??
    private var hrffa: MLModel? {
        if let cached = hrffaStorage { return cached }
        let loaded = Self.loadModel(named: "hrffa", computeUnits: .all)
        hrffaStorage = .some(loaded)
        return loaded
    }
    private var hyperswapDisabled = false
    private var xsegDisabled = false
    private var gpenDisabled = false
    private var hrffaDisabled = false
    /// Why the fallback engine ran, surfaced in the final status.
    private(set) var engineFallbackReason: String?
    private var previousOcclusionMask: [Float]?
    private var occlusionLowCount: [UInt8]?
    // Build 19 motion/identity state.
    private var lastRawCenter: CGPoint?
    private var lastSmoothedCenter: CGPoint?
    private var faceVelocity = CGVector(dx: 0, dy: 0)
    private var missedFrames = 0
    /// 0 = still, 1 = fast; drives GPEN/unsharp/mask/feather strength.
    private(set) var motionFactor: CGFloat = 0
    private var targetEmbedding: [Float]?
    private var targetEmbeddingSamples = 0
    // Build 20 temporal state: outlier clamp, GPEN hysteresis/EMA,
    // real frame dt for the One-Euro filters.
    private var suspectFrames = 0
    private var lastSmoothedKeypoints: [CGPoint]?
    private var gpenWeightEMA: Float?
    private var gpenOn = false
    private var gpenFade: Float = 0
    // Build 22 anti-phasing state: colour-correction EMA (hand in
    // frame must not pump face brightness), warp-scale slew state.
    private var colorGainEMA: [Float]?
    private var colorTargetMeanEMA: [Float]?
    private var colorSwappedMeanEMA: [Float]?
    private var skinLuminanceEMA: Float?
    private var lastLogEyeDistance: Double?
    private var faceWidthEMA: CGFloat = 0
    var frameInterval: Double = 1.0 / 30.0
    private var keypointFilters = (0..<10).map { _ in OneEuroFilter() }
    private var bboxFilters = (0..<4).map { _ in OneEuroFilter() }

    /// Highest SCRFD score seen across all detection attempts, shown in
    /// the no-face error so a screenshot tells us how close it got.
    private(set) var lastBestScore: Float = 0

    /// True when no swap network is bundled: the aligned source face
    /// is pasted onto the target instead, so the app still runs.
    var isAlignOnlyMode: Bool {
        !Self.modelBundled("hyperswap_1b_256")
    }

    static func modelBundled(_ name: String) -> Bool {
        Bundle.main.url(forResource: name, withExtension: "mlmodelc") != nil
    }

    var engineDescription: String {
        if Self.modelBundled("hyperswap_1b_256") {
            var parts = ["HyperSwap 256"]
            if Self.modelBundled("xseg_3") { parts.append("XSeg occlusion") }
            if Self.modelBundled("gpen_bfr_256") { parts.append("GPEN enhance") }
            if Self.modelBundled("hrffa") { parts.append("68pt lock") }
            parts.append("identity boost")
            parts.append("anti-phase")
            return parts.joined(separator: " + ")
        }
        return "no swap model bundled"
    }

    init() {
        arcFace = Self.loadModel(named: "ArcFace", computeUnits: .all)
    }

    private static func loadModel(named name: String,
                                  computeUnits: MLComputeUnits) -> MLModel? {
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
            return nil
        }
        let config = MLModelConfiguration()
        // .all lets CoreML use the Neural Engine, which keeps the big
        // swap network's activations out of app memory. Build 12 used
        // CPU+GPU for everything and closed at 1% — memory pressure is
        // the prime suspect, so the heavy models go back to .all and
        // the rarely-used backup detector stays CPU-only.
        config.computeUnits = computeUnits
        return try? MLModel(contentsOf: url, configuration: config)
    }

    // MARK: - Public entry point

    /// Process in 3-second checkpointed segments inside `jobDirectory`
    /// (when given): each finished segment is saved and reported via
    /// `segmentComplete`, so if Eli leaves the app and iOS kills it,
    /// the next launch resumes from the last segment instead of
    /// losing the whole run.
    func processVideo(source: UIImage,
                      videoURL: URL,
                      jobDirectory: URL? = nil,
                      resumeFromSegment: Int = 0,
                      initialSwappedFrames: Int = 0,
                      progress: @escaping (Double) -> Void,
                      status: @escaping (String) -> Void = { _ in },
                      segmentComplete: @escaping (Int, Int) -> Void = { _, _ in }) async throws -> URL {
        guard let sourceBuffer = Self.pixelBuffer(from: source) else {
            throw PipelineError.noFaceInSource("could not read the photo pixels")
        }
        lastBestScore = 0
        // allowManual: Eli's source photo is all face. If every detector
        // still misses it, fall back to template-proportion keypoints for
        // a frame-filling face instead of refusing to run.
        guard let sourceFace = try detectWithFallbacks(frame: sourceBuffer,
                                                       exhaustive: true,
                                                       allowManual: true)
            .max(by: { $0.bbox.width * $0.bbox.height < $1.bbox.width * $1.bbox.height }) else {
            throw PipelineError.noFaceInSource(
                "best score \(String(format: "%.3f", lastBestScore)), photo \(CVPixelBufferGetWidth(sourceBuffer))x\(CVPixelBufferGetHeight(sourceBuffer))")
        }
        let usableSourceFace = Self.isUsable(sourceFace)
            ? sourceFace
            : Self.manualAllFace(frame: sourceBuffer)
        status("Source face found (\(usableSourceFace.method)). Swapping faces…")
        let sourceAligned128 = align(frame: sourceBuffer, keypoints: usableSourceFace.keypoints, size: 128)
        var sourceEmbedding: [Float]? = nil
        if !isAlignOnlyMode && arcFace != nil {
            status("Source face found (\(usableSourceFace.method)). Engine: \(engineDescription). Reading the face…")
            sourceEmbedding = try embedding(forAligned112: align(frame: sourceBuffer,
                                                                 keypoints: usableSourceFace.keypoints,
                                                                 size: 112))
            // Build 19 keeps ArcFace for the first frames to sample
            // the target identity (identity extrapolation), then frees
            // it in hyperswapSwap. Without HyperSwap, free it now.
            if !Self.modelBundled("hyperswap_1b_256") {
                arcFace = nil
            }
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
        let rawFPS = Double(nominalFrameRate)
        let fps = rawFPS.isFinite && rawFPS > 0 ? min(max(rawFPS, 1), 120) : 30
        frameInterval = 1.0 / fps
        let durationSeconds = duration.seconds.isFinite ? max(0, duration.seconds) : 0
        let totalFrames = max(1, Int(min(durationSeconds * fps, 1_000_000)))
        // Bake the track's preferredTransform into the frames: a portrait
        // phone/Chrome video is often stored landscape with a rotation
        // flag, and detectors cannot see a sideways face. Processing and
        // writing in display orientation removes that whole failure class.
        let displayRect = CGRect(origin: .zero, size: naturalSize)
            .applying(preferredTransform).standardized
        guard displayRect.width.isFinite, displayRect.height.isFinite,
              displayRect.width > 0, displayRect.height > 0 else {
            throw PipelineError.invalidVideo("zero-size video track")
        }
        // Cap the processing size. A 4K frame means ~33 MB per BGRA
        // buffer and this pipeline holds several at once (reader,
        // oriented, detection canvases, paste copy, encoder) next to
        // ~350 MB of models — exactly how an app gets killed at 1%.
        // 1280 on the long side keeps faces plenty large for a 128px
        // swap while cutting frame memory by up to 9x.
        let maxDimension: CGFloat = 1600
        let downscale = min(1, maxDimension / max(displayRect.width, displayRect.height))
        var width = Int((displayRect.width * downscale).rounded())
        var height = Int((displayRect.height * downscale).rounded())
        width -= width % 2 // H.264 wants even dimensions
        height -= height % 2
        guard width > 0, height > 0 else {
            throw PipelineError.invalidVideo("zero-size video track")
        }
        status("Video \(Int(displayRect.width))x\(Int(displayRect.height)), processing at \(width)x\(height). Swapping faces…")
        let orientationTransform = AffineTransform(
            a: preferredTransform.a * downscale, b: preferredTransform.b * downscale,
            c: preferredTransform.c * downscale, d: preferredTransform.d * downscale,
            tx: (preferredTransform.tx - displayRect.minX) * downscale,
            ty: (preferredTransform.ty - displayRect.minY) * downscale)
        let needsOrientationWarp = downscale < 1
            || abs(preferredTransform.a - 1) > 0.001
            || abs(preferredTransform.d - 1) > 0.001
            || abs(preferredTransform.b) > 0.001
            || abs(preferredTransform.c) > 0.001
            || Int(naturalSize.width) != width
            || Int(naturalSize.height) != height

        let segmentSeconds = 3.0
        let segmentCount = max(1, Int(ceil(durationSeconds / segmentSeconds)))
        let workDirectory = jobDirectory ?? FileManager.default.temporaryDirectory
        try? FileManager.default.createDirectory(at: workDirectory,
                                                 withIntermediateDirectories: true)
        func segmentURL(_ segment: Int) -> URL {
            workDirectory.appendingPathComponent(String(format: "segment-%03d.mp4", segment))
        }

        var swappedFrames = initialSwappedFrames
        var frameIndex = Int(Double(resumeFromSegment) * segmentSeconds * fps)
        var lastTargetFace: FaceDetection? = nil
        var framesSinceFace = 0

        for segment in resumeFromSegment..<segmentCount {
            let segmentStart = Double(segment) * segmentSeconds
            let reader = try AVAssetReader(asset: asset)
            reader.timeRange = CMTimeRange(
                start: CMTime(seconds: segmentStart, preferredTimescale: 600),
                duration: CMTime(seconds: segmentSeconds, preferredTimescale: 600))
            let readerOutput = AVAssetReaderTrackOutput(
                track: videoTrack,
                outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            )
            readerOutput.alwaysCopiesSampleData = false
            guard reader.canAdd(readerOutput) else {
                throw PipelineError.invalidVideo("cannot read video track")
            }
            reader.add(readerOutput)

            let outputURL = segmentURL(segment)
            try? FileManager.default.removeItem(at: outputURL)
            let writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)
            let writerInput = AVAssetWriterInput(mediaType: .video, outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: width,
                AVVideoHeightKey: height,
                AVVideoCompressionPropertiesKey: [
                    // Build 19: compression was a motion-blur suspect.
                    // Roughly double the bitrate, keyframe twice as
                    // often, High profile; bigger files are fine.
                    // Build 22: keyframe every 0.5s made quality
                    // breathe at 2Hz (sharp keyframe, sagging P
                    // frames) — one phasing suspect. 2s GOP at a
                    // higher bitrate keeps quality steadier.
                    AVVideoAverageBitRateKey: min(32_000_000, max(6_000_000, width * height * 16)),
                    AVVideoExpectedSourceFrameRateKey: Int(fps.rounded()),
                    AVVideoMaxKeyFrameIntervalKey: max(1, Int(fps.rounded()) * 2),
                    AVVideoMaxKeyFrameIntervalDurationKey: 2.0,
                    AVVideoAllowFrameReorderingKey: true,
                    // HighAutoLevel, not a fixed level: AVFoundation
                    // has no High50 constant (build 26 archive
                    // failed on it); auto lets the encoder pick the
                    // level the resolution/bitrate needs.
                    AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                ],
                AVVideoColorPropertiesKey: [
                    AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                    AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                    AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
                ],
            ])
            writerInput.expectsMediaDataInRealTime = false
            writerInput.transform = .identity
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

            var firstPresentationTime: CMTime? = nil
            while true {
                // One autorelease pool per frame (see build 13).
                let iteration: (finished: Bool, didSwap: Bool)? = try autoreleasepool {
                    guard let sample = readerOutput.copyNextSampleBuffer() else {
                        return (finished: true, didSwap: false)
                    }
                    guard let rawFrame = CMSampleBufferGetImageBuffer(sample) else {
                        return (finished: false, didSwap: false)
                    }
                    let frame = needsOrientationWarp
                        ? Self.warp(source: rawFrame, affine: orientationTransform,
                                    width: width, height: height)
                        : rawFrame
                    let rawPresentationTime = CMSampleBufferGetPresentationTimeStamp(sample)
                    // A sample exactly on the 3s boundary belongs to
                    // the next segment's reader; appending it here too
                    // would duplicate a frame at every checkpoint join.
                    if segment < segmentCount - 1,
                       rawPresentationTime.seconds >= segmentStart + segmentSeconds - 0.001 {
                        return (finished: false, didSwap: false)
                    }
                    if firstPresentationTime == nil { firstPresentationTime = rawPresentationTime }
                    let presentationTime = CMTimeSubtract(rawPresentationTime,
                                                          firstPresentationTime ?? .zero)
                    // Exhaustive retries every frame while the face is
                    // lost (motion blur is exactly when detection
                    // fails), not just every 30th frame.
                    let exhaustive = frameIndex == 0 || frameIndex % 30 == 0
                        || framesSinceFace > 0
                    let (processed, didSwap) = try processFrame(
                        frame,
                        sourceAligned128: sourceAligned128,
                        sourceEmbedding: sourceEmbedding,
                        shouldDetect: true,
                        exhaustive: exhaustive,
                        lastFace: framesSinceFace < 3 ? lastTargetFace : nil)
                    if let detected = lastDetectedFace {
                        lastTargetFace = detected
                        framesSinceFace = 0
                    } else {
                        framesSinceFace += 1
                    }
                    while !writerInput.isReadyForMoreMediaData {
                        if writer.status == .failed {
                            throw PipelineError.processingFailed(writer.error?.localizedDescription ?? "writer failed")
                        }
                        Thread.sleep(forTimeInterval: 0.005)
                    }
                    if !adaptor.append(processed, withPresentationTime: presentationTime) {
                        throw PipelineError.processingFailed(writer.error?.localizedDescription ?? "failed to append frame")
                    }
                    return (finished: false, didSwap: didSwap)
                }
                guard let iteration, !iteration.finished else { break }
                if iteration.didSwap {
                    swappedFrames += 1
                    if swappedFrames == 1 {
                        status("Target face found. Swapping faces…")
                    }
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
            segmentComplete(segment + 1, swappedFrames)
            if segmentCount > 1 {
                status("Checkpoint saved (part \(segment + 1) of \(segmentCount)). You can leave the app — it will resume from here.")
            }
        }

        guard swappedFrames > 0 else {
            throw PipelineError.processingFailed(
                "no face was found in the target video, so nothing was swapped. Try a clip where a face is clearly visible.")
        }
        if let engineFallbackReason {
            status("Swapped \(swappedFrames) frames (\(engineFallbackReason)). Finishing the video…")
        } else {
            status("Swapped \(swappedFrames) frames. Finishing the video…")
        }
        let segmentURLs = (0..<segmentCount).map(segmentURL)
        let joinedURL = try await Self.joinSegments(segmentURLs, in: workDirectory)
        let finalURL = await Self.muxAudio(videoURL: joinedURL, originalAsset: asset)
        progress(1)
        return finalURL
    }

    /// Concatenate checkpoint segments into one video (passthrough).
    private static func joinSegments(_ segmentURLs: [URL], in directory: URL) async throws -> URL {
        if segmentURLs.count == 1 { return segmentURLs[0] }
        let composition = AVMutableComposition()
        guard let compositionVideo = composition.addMutableTrack(
                withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            throw PipelineError.processingFailed("could not join video parts")
        }
        var insertTime = CMTime.zero
        for url in segmentURLs {
            let segmentAsset = AVURLAsset(url: url)
            let tracks = try await segmentAsset.load(.tracks)
            guard let track = tracks.first(where: { $0.mediaType == .video }) else { continue }
            let segmentDuration = try await segmentAsset.load(.duration)
            guard segmentDuration.seconds > 0 else { continue }
            try compositionVideo.insertTimeRange(
                CMTimeRange(start: .zero, duration: segmentDuration),
                of: track, at: insertTime)
            insertTime = CMTimeAdd(insertTime, segmentDuration)
        }
        let joinedURL = directory.appendingPathComponent("joined.mp4")
        try? FileManager.default.removeItem(at: joinedURL)
        guard let export = AVAssetExportSession(
            asset: composition, presetName: AVAssetExportPresetPassthrough) else {
            throw PipelineError.processingFailed("could not join video parts")
        }
        export.outputURL = joinedURL
        export.outputFileType = .mp4
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            export.exportAsynchronously { continuation.resume() }
        }
        guard export.status == .completed else {
            throw PipelineError.processingFailed("could not join video parts")
        }
        return joinedURL
    }

    /// Most recent target-frame detection, for temporal fallback.
    private var lastDetectedFace: FaceDetection?

    /// Copy the original video's audio track onto the swapped video.
    /// Returns the silent video unchanged if there is no audio or the
    /// mux fails, so audio can never break a finished swap.
    private static func muxAudio(videoURL: URL, originalAsset: AVAsset) async -> URL {
        do {
            let swappedAsset = AVURLAsset(url: videoURL)
            let swappedTracks = try await swappedAsset.load(.tracks)
            let originalTracks = try await originalAsset.load(.tracks)
            guard let videoTrack = swappedTracks.first(where: { $0.mediaType == .video }),
                  let audioTrack = originalTracks.first(where: { $0.mediaType == .audio }) else {
                return videoURL
            }
            let videoDuration = try await swappedAsset.load(.duration)
            let audioDuration = try await originalAsset.load(.duration)
            let duration = CMTimeMinimum(videoDuration, audioDuration)
            guard duration.seconds > 0 else { return videoURL }

            let composition = AVMutableComposition()
            guard let compositionVideo = composition.addMutableTrack(
                    withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid),
                  let compositionAudio = composition.addMutableTrack(
                    withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) else {
                return videoURL
            }
            let range = CMTimeRange(start: .zero, duration: duration)
            try compositionVideo.insertTimeRange(range, of: videoTrack, at: .zero)
            try compositionAudio.insertTimeRange(range, of: audioTrack, at: .zero)

            let muxedURL = FileManager.default.temporaryDirectory
                .appendingPathComponent("faceswap-final-\(UUID().uuidString).mp4")
            guard let export = AVAssetExportSession(
                asset: composition, presetName: AVAssetExportPresetPassthrough) else {
                return videoURL
            }
            export.outputURL = muxedURL
            export.outputFileType = .mp4
            export.shouldOptimizeForNetworkUse = true
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                export.exportAsynchronously { continuation.resume() }
            }
            return export.status == .completed ? muxedURL : videoURL
        } catch {
            return videoURL
        }
    }

    /// Reject degenerate detections before they can produce a wild
    /// alignment transform (near-identical keypoints -> enormous scale
    /// -> integer-overflow traps in paste-back).
    private static func isUsable(_ face: FaceDetection) -> Bool {
        guard face.keypoints.count == 5,
              face.bbox.width > 8, face.bbox.height > 8,
              face.bbox.width.isFinite, face.bbox.height.isFinite else {
            return false
        }
        for point in face.keypoints where !point.x.isFinite || !point.y.isFinite {
            return false
        }
        let eyeDistance = hypot(face.keypoints[1].x - face.keypoints[0].x,
                                face.keypoints[1].y - face.keypoints[0].y)
        return eyeDistance > 4
    }

    /// Temporal smoothing for tracking: One-Euro filters per keypoint
    /// coordinate and bbox edge. Still face = heavy smoothing (no
    /// swimming), fast face = filter opens up (no lag/drag). A big
    /// jump (scene cut) resets the filters and snaps.
    private func oneEuroSmoothed(_ face: FaceDetection,
                                 previous: FaceDetection?) -> FaceDetection {
        var face = face
        let faceWidth = max(face.bbox.width, 1)
        if let previous {
            let jump = hypot(face.bbox.midX - previous.bbox.midX,
                             face.bbox.midY - previous.bbox.midY)
            if jump > faceWidth * 0.6 {
                resetTemporalState()
            } else if let lastSmoothedCenter {
                // Innovation clamp (build 20): a detection whose
                // centre disagrees with the predicted centre by more
                // than ~6% of face width is either an outlier (single
                // frame: shift it back to the gate, shape preserved)
                // or a real sustained jump (3 frames: accept + reset).
                // Hard rejection fails at direction reversals, where
                // innovation is legitimately ~2x velocity; clamping
                // keeps reversal overshoot ~1px while cutting a +25px
                // outlier's paste movement 21px -> ~7px in simulation.
                let cappedVelocity = CGVector(
                    dx: min(max(faceVelocity.dx, -0.14 * faceWidth), 0.14 * faceWidth),
                    dy: min(max(faceVelocity.dy, -0.14 * faceWidth), 0.14 * faceWidth))
                let predicted = CGPoint(x: lastSmoothedCenter.x + cappedVelocity.dx,
                                        y: lastSmoothedCenter.y + cappedVelocity.dy)
                let rawCenter = CGPoint(x: face.bbox.midX, y: face.bbox.midY)
                let innovation = CGVector(dx: rawCenter.x - predicted.x,
                                          dy: rawCenter.y - predicted.y)
                let innovationLength = hypot(innovation.dx, innovation.dy)
                let gate = max(8, 0.06 * faceWidth)
                if innovationLength > gate {
                    suspectFrames += 1
                    if suspectFrames >= 3 {
                        resetTemporalState()
                    } else {
                        let scale = gate / innovationLength
                        let shift = CGVector(
                            dx: predicted.x + innovation.dx * scale - rawCenter.x,
                            dy: predicted.y + innovation.dy * scale - rawCenter.y)
                        face = FaceDetection(
                            bbox: face.bbox.offsetBy(dx: shift.dx, dy: shift.dy),
                            keypoints: face.keypoints.map {
                                CGPoint(x: $0.x + shift.dx, y: $0.y + shift.dy)
                            },
                            score: face.score, method: face.method)
                    }
                } else {
                    suspectFrames = 0
                }
                // Per-keypoint residual clamp: one wild keypoint must
                // not warp the whole face.
                if let lastSmoothedKeypoints,
                   lastSmoothedKeypoints.count == face.keypoints.count {
                    let limit = 0.10 * faceWidth
                    var clampedPoints = face.keypoints
                    for index in clampedPoints.indices {
                        let expected = CGPoint(
                            x: lastSmoothedKeypoints[index].x + cappedVelocity.dx,
                            y: lastSmoothedKeypoints[index].y + cappedVelocity.dy)
                        let dx = clampedPoints[index].x - expected.x
                        let dy = clampedPoints[index].y - expected.y
                        let length = hypot(dx, dy)
                        if length > limit {
                            clampedPoints[index] = CGPoint(
                                x: expected.x + dx * limit / length,
                                y: expected.y + dy * limit / length)
                        }
                    }
                    face = FaceDetection(bbox: face.bbox, keypoints: clampedPoints,
                                         score: face.score, method: face.method)
                }
            }
        }
        if missedFrames > 0 {
            for i in keypointFilters.indices { keypointFilters[i].resetDerivative() }
            for i in bboxFilters.indices { bboxFilters[i].resetDerivative() }
        }
        lastRawCenter = CGPoint(x: face.bbox.midX, y: face.bbox.midY)
        var keypoints: [CGPoint] = []
        for (index, point) in face.keypoints.enumerated() {
            let x = keypointFilters[index * 2].filter(Double(point.x), dt: frameInterval)
            let y = keypointFilters[index * 2 + 1].filter(Double(point.y), dt: frameInterval)
            keypoints.append(CGPoint(x: x, y: y))
        }
        let bbox = CGRect(
            x: bboxFilters[0].filter(Double(face.bbox.minX), dt: frameInterval),
            y: bboxFilters[1].filter(Double(face.bbox.minY), dt: frameInterval),
            width: bboxFilters[2].filter(Double(face.bbox.width), dt: frameInterval),
            height: bboxFilters[3].filter(Double(face.bbox.height), dt: frameInterval))
        // Warp-scale slew limit (build 22): keypoint noise and
        // expression changed crop zoom frame to frame (blur
        // pulsing). Eye distance may only change 0.6%/frame
        // (~18%/s, plenty for leaning in); excess is scaled out
        // around the keypoint centroid.
        if keypoints.count == 5 {
            let eyeDistance = hypot(keypoints[1].x - keypoints[0].x,
                                    keypoints[1].y - keypoints[0].y)
            if eyeDistance > 4 {
                let logDistance = log(Double(eyeDistance))
                if let lastLogEyeDistance {
                    let clamped = min(max(logDistance,
                                          lastLogEyeDistance - 0.006),
                                      lastLogEyeDistance + 0.006)
                    if abs(clamped - logDistance) > 0.0001 {
                        let factor = CGFloat(exp(clamped - logDistance))
                        let centroid = CGPoint(
                            x: keypoints.reduce(0) { $0 + $1.x } / 5,
                            y: keypoints.reduce(0) { $0 + $1.y } / 5)
                        keypoints = keypoints.map {
                            CGPoint(x: centroid.x + ($0.x - centroid.x) * factor,
                                    y: centroid.y + ($0.y - centroid.y) * factor)
                        }
                    }
                    self.lastLogEyeDistance = clamped
                } else {
                    lastLogEyeDistance = logDistance
                }
            }
        }
        let smoothedCenter = CGPoint(x: bbox.midX, y: bbox.midY)
        if let lastSmoothedCenter {
            faceVelocity = CGVector(
                dx: faceVelocity.dx * 0.5 + (smoothedCenter.x - lastSmoothedCenter.x) * 0.5,
                dy: faceVelocity.dy * 0.5 + (smoothedCenter.y - lastSmoothedCenter.y) * 0.5)
            let velocityCap = 0.14 * faceWidth
            faceVelocity = CGVector(
                dx: min(max(faceVelocity.dx, -velocityCap), velocityCap),
                dy: min(max(faceVelocity.dy, -velocityCap), velocityCap))
        }
        lastSmoothedCenter = smoothedCenter
        lastSmoothedKeypoints = keypoints
        // Motion factor from SMOOTHED velocity with a noise deadband
        // (build 19 used raw centre: a still face read 0.22-0.44 from
        // detection noise alone, so GPEN/unsharp/feather strengths
        // wandered per frame and pulsed).
        let speed = hypot(faceVelocity.dx, faceVelocity.dy)
        let instant = min(1, max(0, (speed - 0.015 * faceWidth)
                                     / max(0.045 * faceWidth, 1)))
        motionFactor = motionFactor * 0.75 + instant * 0.25
        missedFrames = 0
        return FaceDetection(bbox: bbox, keypoints: keypoints,
                             score: face.score, method: face.method)
    }

    private func resetTemporalState() {
        for i in keypointFilters.indices { keypointFilters[i].reset() }
        for i in bboxFilters.indices { bboxFilters[i].reset() }
        previousOcclusionMask = nil
        occlusionLowCount = nil
        lastRawCenter = nil
        lastSmoothedCenter = nil
        lastSmoothedKeypoints = nil
        faceVelocity = CGVector(dx: 0, dy: 0)
        motionFactor = 0
        suspectFrames = 0
        lastLogEyeDistance = nil
        colorGainEMA = nil
        colorTargetMeanEMA = nil
        colorSwappedMeanEMA = nil
        skinLuminanceEMA = nil
    }

    private func processFrame(_ frame: CVPixelBuffer,
                              sourceAligned128: CVPixelBuffer,
                              sourceEmbedding: [Float]?,
                              shouldDetect: Bool,
                              exhaustive: Bool,
                              lastFace: FaceDetection?) throws -> (CVPixelBuffer, Bool) {
        var detected: FaceDetection? = nil
        if shouldDetect {
            var faces = try detectWithFallbacks(frame: frame, exhaustive: exhaustive)
                .filter { Self.isUsable($0) }
            if faces.isEmpty, let lastFace {
                // ROI retry around the predicted position: a
                // motion-blurred face that full-frame detection
                // misses is often visible in an upscaled crop.
                faces = roiDetect(frame: frame, predicted: lastFace)
                    .filter { Self.isUsable($0) }
            }
            // Track identity: pick the candidate nearest the
            // predicted face, not simply the largest, so the swap
            // cannot jump to another person/object mid-motion.
            if let lastFace, faces.count > 1 {
                let predictedCenter = CGPoint(
                    x: lastFace.bbox.midX + faceVelocity.dx,
                    y: lastFace.bbox.midY + faceVelocity.dy)
                let faceWidth = max(lastFace.bbox.width, 1)
                detected = faces.max(by: { lhs, rhs in
                    func trackScore(_ candidate: FaceDetection) -> CGFloat {
                        let distance = hypot(candidate.bbox.midX - predictedCenter.x,
                                             candidate.bbox.midY - predictedCenter.y)
                        return Self.iou(candidate.bbox, lastFace.bbox)
                            - 0.5 * distance / faceWidth
                    }
                    return trackScore(lhs) < trackScore(rhs)
                })
            } else {
                detected = faces.max(by: {
                    $0.bbox.width * $0.bbox.height < $1.bbox.width * $1.bbox.height
                })
            }
            if let face = detected {
                // 68-point refinement first (steadier geometry than
                // detector 5pt, locks through motion blur), then
                // innovation clamp + One-Euro smoothing.
                let refined = refineWithLandmarker(frame: frame, face: face)
                detected = oneEuroSmoothed(refined, previous: lastFace)
            }
            lastDetectedFace = detected
        }
        var face = detected ?? lastFace
        let isStale = detected == nil && face != nil
        if detected == nil, let stale = face {
            // Detection often fails exactly when motion blur peaks.
            // Extrapolate along the tracked velocity for at most 3
            // frames (caller drops lastFace after that): build 19
            // extrapolated up to 8 frames, painting a displaced
            // ghost face up to ~63px from the real head — the
            // "multiple faces" Eli reported. A brief original-face
            // frame beats a floating ghost.
            missedFrames += 1
            let offset = CGVector(dx: faceVelocity.dx * CGFloat(missedFrames),
                                  dy: faceVelocity.dy * CGFloat(missedFrames))
            face = FaceDetection(
                bbox: stale.bbox.offsetBy(dx: offset.dx, dy: offset.dy),
                keypoints: stale.keypoints.map {
                    CGPoint(x: $0.x + offset.dx, y: $0.y + offset.dy)
                },
                score: stale.score, method: stale.method)
        }
        guard let face else {
            return (frame, false) // 0 faces: copy frame unchanged
        }
        if let sourceEmbedding {
            // Primary: HyperSwap native 256 + XSeg occlusion + GPEN.
            if !hyperswapDisabled, Self.modelBundled("hyperswap_1b_256") {
                do {
                    let transform = Self.alignmentTransform(
                        keypoints: face.keypoints, size: 256, useArcFace128: true)
                    let alignedTarget = align(frame: frame, keypoints: face.keypoints,
                                              size: 256, useArcFace128: true)
                    let (swapped, mask) = try hyperswapSwap(
                        aligned256: alignedTarget,
                        sourceEmbedding: sourceEmbedding,
                        faceWidth: face.bbox.width,
                        allowIdentitySample: !isStale)
                    // Fixed feather: modulating it with motion made
                    // the paste edge pulse frame to frame.
                    return (paste(swapped: swapped, into: frame,
                                  transform: transform, occlusionMask: mask,
                                  feather: 0.14), true)
                } catch {
                    // Build 19 dropped the inswapper fallback model
                    // (Eli confirmed HyperSwap quality; saves ~264MB
                    // per download). Fail visibly instead of silently
                    // producing worse output.
                    hyperswapDisabled = true
                    engineFallbackReason = "HyperSwap failed (\(error.localizedDescription))"
                    throw error
                }
            }
            // Fallback: inswapper pixel boost for larger faces, plain
            // 128 for small ones (build 16 path).
            let swapSize = face.bbox.width > 170 ? 256 : 128
            let transform = Self.alignmentTransform(keypoints: face.keypoints, size: swapSize)
            let alignedTarget = align(frame: frame, keypoints: face.keypoints, size: swapSize)
            let swapped = try swap(aligned: alignedTarget,
                                   sourceEmbedding: sourceEmbedding, size: swapSize)
            return (paste(swapped: swapped, into: frame, transform: transform), true)
        }
        // Align-only fallback (no swap model bundled).
        let transform = Self.alignmentTransform(keypoints: face.keypoints, size: 128)
        return (paste(swapped: sourceAligned128, into: frame, transform: transform), true)
    }

    // MARK: - HyperSwap 1b 256 + XSeg occlusion + GPEN enhance (build 17)

    /// Native 256 swap. Returns the swapped crop and the XSeg
    /// occlusion mask (256x256, 1 = swap allowed) computed on the
    /// ORIGINAL aligned crop, so hands/food in front of the face keep
    /// their original pixels instead of phasing through.
    private func hyperswapSwap(aligned256: CVPixelBuffer,
                               sourceEmbedding: [Float],
                               faceWidth: CGFloat,
                               allowIdentitySample: Bool = true) throws -> (CVPixelBuffer, [Float]?) {
        guard let hyperswap else {
            throw PipelineError.modelMissing("hyperswap_1b_256.mlmodelc")
        }
        let mask = xsegDisabled ? nil : occlusionMask(aligned256: aligned256)
        // Only sample target identity from a real, calm detection:
        // stale/misaligned/occluded frames poison the extrapolation.
        if allowIdentitySample && motionFactor < 0.5 {
            sampleTargetEmbedding(aligned256: aligned256)
        }
        let identity = boostedIdentity(source: sourceEmbedding)
        let target = try Self.multiArray(from: aligned256) { (Float($0) / 255.0 - 0.5) / 0.5 }
        let source = try MLMultiArray(shape: [1, 512], dataType: .float32)
        for (i, value) in identity.enumerated() { source[i] = NSNumber(value: value) }
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "source": MLFeatureValue(multiArray: source),
            "target": MLFeatureValue(multiArray: target),
        ])
        let output = try hyperswap.prediction(from: provider)
        guard let array = output.featureValue(for: "output")?.multiArrayValue else {
            throw PipelineError.processingFailed("hyperswap output must be named output")
        }
        let raw = Self.values(of: array)
        guard raw.count >= 3 * 256 * 256, raw.allSatisfy({ $0.isFinite }) else {
            throw PipelineError.processingFailed("hyperswap produced invalid output")
        }
        var values = Array(raw.prefix(3 * 256 * 256)).map { min(1, max(0, $0 * 0.5 + 0.5)) }
        // GPEN enhance at moderate blend, only when the face is large
        // enough for the detail to be visible (it costs a second
        // network pass and frame-independent restorers can flicker).
        // GPEN hysteresis + smoothed blend weight (build 20): the
        // hard faceWidth > 120 gate toggled the enhancer on/off as
        // the bbox jittered across the threshold (visible pop), and
        // the per-frame weight wandered with noisy motionFactor.
        faceWidthEMA = faceWidthEMA == 0
            ? faceWidth
            : faceWidthEMA * 0.8 + faceWidth * 0.2
        if faceWidthEMA > 130 { gpenOn = true }
        if faceWidthEMA < 110 { gpenOn = false }
        // Build 22: GPEN weight is FIXED and the on/off gate fades
        // over ~20 frames. Build 21 drove GPEN+unsharp+detail all
        // from motionFactor, so sharpness pumped in phase with
        // motion, and the size gate toggled 0.6 weight in one frame.
        gpenFade = min(1, max(0, gpenFade + (gpenOn ? 0.05 : -0.05)))
        if !gpenDisabled, gpenFade > 0.01, Self.modelBundled("gpen_bfr_256") {
            if let enhanced = try? gpenEnhance(values: values) {
                let weight = 0.60 * gpenFade
                gpenWeightEMA = weight
                values = Self.blendEnhancer(swapped: values, enhanced: enhanced,
                                            size: 256, weight: weight)
            } else {
                gpenDisabled = true
            }
        }
        // Detail transfer from the target reintroduces target
        // features (and blurred detail when moving), so it is cut
        // hard; unsharp rises with motion instead. Mouth-occlusion
        // preservation inside enhance() still applies.
        // Fixed detail/unsharp (build 22): motion-driven strengths
        // pumped sharpness frame to frame. Colour stats exclude
        // XSeg-vetoed pixels and are EMA-smoothed inside enhance().
        let enhanced = enhance(swapped: values, alignedTarget: aligned256, size: 256,
                               colorBlend: 0.45,
                               detailStrength: 0.07,
                               unsharpStrength: 0.45,
                               occlusionMask: mask,
                               mouthCenterYFraction: 0.72)
        return (Self.pixelBuffer(fromPlanarRGB: enhanced, size: 256), mask)
    }

    /// Sample the target person's identity from the first frames
    /// (EMA), then free ArcFace. Used to extrapolate the source
    /// identity away from the target so the new face reads clearly.
    private func sampleTargetEmbedding(aligned256: CVPixelBuffer) {
        guard targetEmbeddingSamples < 12, arcFace != nil else { return }
        let keypoints = Self.arcFace128TemplateNormalized.map {
            CGPoint(x: $0.x * 256, y: $0.y * 256)
        }
        let aligned112 = align(frame: aligned256, keypoints: keypoints, size: 112)
        guard let embedding = try? embeddingOnce(forAligned112: aligned112) else { return }
        if let existing = targetEmbedding {
            var averaged = zip(existing, embedding).map { $0 * 0.7 + $1 * 0.3 }
            let norm = sqrt(averaged.reduce(Float(0)) { $0 + $1 * $1 })
            if norm.isFinite, norm > 0 { averaged = averaged.map { $0 / norm } }
            targetEmbedding = averaged
        } else {
            targetEmbedding = embedding
        }
        targetEmbeddingSamples += 1
        if targetEmbeddingSamples >= 12 {
            arcFace = nil // free weights for the rest of the run
        }
    }

    /// FaceFusion-style identity weight: extrapolate the source
    /// embedding away from the target, emb = normalize(src +
    /// 0.3*(src - tgt)). Local test: target cosine 0.012 -> -0.095
    /// (visibly less of the target person) with source cosine
    /// 0.810 -> 0.801 and no artifacts on the panel.
    private func boostedIdentity(source: [Float]) -> [Float] {
        guard let targetEmbedding, targetEmbedding.count == source.count else {
            return source
        }
        var boosted = zip(source, targetEmbedding).map { $0 + 0.3 * ($0 - $1) }
        let norm = sqrt(boosted.reduce(Float(0)) { $0 + $1 * $1 })
        guard norm.isFinite, norm > 0 else { return source }
        boosted = boosted.map { $0 / norm }
        return boosted
    }

    /// XSeg soft mask on the original crop: blur, clip [0.5, 1],
    /// remap to [0, 1] (erodes/sharpens the veto), then temporal
    /// hysteresis — a new occluder cuts immediately, the mask only
    /// re-opens gradually so edges do not flicker.
    private func occlusionMask(aligned256: CVPixelBuffer) -> [Float]? {
        guard Self.modelBundled("xseg_3"), let xseg else { return nil }
        do {
            let input = try Self.nhwcBGRArray(from: aligned256)
            let provider = try MLDictionaryFeatureProvider(
                dictionary: ["input": MLFeatureValue(multiArray: input)])
            let output = try xseg.prediction(from: provider)
            guard let array = output.featureValue(for: "output")?.multiArrayValue else {
                xsegDisabled = true
                return nil
            }
            var mask = Self.values(of: array)
            guard mask.count >= 256 * 256, mask.allSatisfy({ $0.isFinite }) else {
                xsegDisabled = true
                return nil
            }
            mask = Array(mask.prefix(256 * 256))
            let rawBlur = Self.boxBlurSingleChannel(mask, size: 256,
                                                    radius: 3, passes: 1)
            // Build 20 ghost fix: smoothstep(0.35, 0.65) makes raw
            // >= 0.65 fully opaque and raw <= 0.35 a full veto.
            mask = rawBlur.map { raw in
                let t = min(1, max(0, (raw - 0.35) / 0.30))
                return t * t * (3 - 2 * t)
            }
            // Build 22 anti-phasing mask (prototype-tuned,
            // build22_mask_proto.py). Build 21 cut alpha instantly
            // on any dip: a raw confidence dip to 0.2-0.35 near a
            // hand mapped to alpha 0, fading the whole face out
            // and back — Eli's phasing. Classify on the RAW value:
            // strong occluder (raw <= 0.15 with spatial support)
            // vetoes immediately; an uncertain dip is held by a
            // central alpha floor + slow drop limit, and only a
            // SUSTAINED low (persistence fuse) is treated as a
            // real intermediate occluder.
            let strongIndicator: [Float] = rawBlur.map { $0 <= 0.15 ? 1 : 0 }
            let support = Self.boxBlurSingleChannel(strongIndicator,
                                                    size: 256, radius: 3,
                                                    passes: 1)
            let strong: [Bool] = zip(strongIndicator, support).map {
                $0.0 > 0 && $0.1 >= 0.30
            }
            let strongFloat: [Float] = strong.map { $0 ? 1 : 0 }
            let strongDilated = Self.boxBlurSingleChannel(strongFloat,
                                                          size: 256, radius: 3,
                                                          passes: 1)
            let nearStrong = Self.boxBlurSingleChannel(strongFloat,
                                                       size: 256, radius: 8,
                                                       passes: 1)
            if occlusionLowCount == nil
                || occlusionLowCount!.count != mask.count {
                occlusionLowCount = [UInt8](repeating: 0, count: mask.count)
            }
            var interiorCount: Float = 0
            var interiorLow: Float = 0
            var interiorStrong: Float = 0
            for y in 0..<256 {
                let ny = (Float(y) - 128) / (256 * 0.44)
                for x in 0..<256 {
                    let index = y * 256 + x
                    if rawBlur[index] < 0.55 {
                        occlusionLowCount![index] = min(
                            12, occlusionLowCount![index] + 1)
                    } else {
                        occlusionLowCount![index] = 0
                    }
                    let nx = (Float(x) - 128) / (256 * 0.38)
                    if nx * nx + ny * ny < 0.70 * 0.70 {
                        interiorCount += 1
                        if rawBlur[index] < 0.55 { interiorLow += 1 }
                        if strong[index] { interiorStrong += 1 }
                    }
                }
            }
            // Broad confidence loss (most of the interior low, almost
            // nothing strong) gets a longer fuse than a local occluder.
            let broadDip = interiorCount > 0
                && interiorLow / interiorCount > 0.70
                && interiorStrong / interiorCount < 0.03
            let persist: UInt8 = broadDip ? 6 : 4
            for y in 0..<256 {
                let ny = (Float(y) - 128) / (256 * 0.44)
                for x in 0..<256 {
                    let index = y * 256 + x
                    let escalated = occlusionLowCount![index] >= persist
                    if nearStrong[index] <= 0, !escalated {
                        let nx = (Float(x) - 128) / (256 * 0.38)
                        let r = sqrt(nx * nx + ny * ny)
                        let taper = min(1, max(0, (0.86 - r) / 0.14))
                        let floor = 0.94 * taper * taper * (3 - 2 * taper)
                        mask[index] = max(mask[index], floor)
                    }
                    if strongDilated[index] > 0 {
                        mask[index] = 0
                    }
                }
            }
            if let previous = previousOcclusionMask,
               previous.count == mask.count {
                for i in mask.indices {
                    let escalated = occlusionLowCount![i] >= persist
                    let dropLimit: Float = escalated ? 0.50
                        : (nearStrong[i] > 0 ? 0.40 : 0.08)
                    if mask[i] < previous[i] - dropLimit {
                        mask[i] = previous[i] - dropLimit
                    }
                    // Re-open capped, except a confident face
                    // (raw >= 0.80) snaps back so no trailing ghost
                    // band follows a departing hand.
                    if rawBlur[i] < 0.80, mask[i] > previous[i] + 0.45 {
                        mask[i] = previous[i] + 0.45
                    }
                    if strongDilated[i] > 0 {
                        mask[i] = 0
                    }
                }
            }
            previousOcclusionMask = mask
            return mask
        } catch {
            xsegDisabled = true
            return nil
        }
    }

    /// HRFFA 68-point refinement (build 20). Detector 5pt (Vision
    /// region centres / SCRFD) jitter and flip convention frame to
    /// frame, so the warp geometry glitched in motion. HRFFA direct
    /// regression on a bbox-centred crop locks through motion blur
    /// (local test: pan 4px/frame + blur k=17, jitter std ~0.5px;
    /// translation error ~1px). Derived 5 points replace the
    /// detector's; any failure keeps the detector geometry.
    private func refineWithLandmarker(frame: CVPixelBuffer,
                                      face: FaceDetection) -> FaceDetection {
        guard !hrffaDisabled, Self.modelBundled("hrffa"), let hrffa else {
            return face
        }
        let faceWidth = max(face.bbox.width, face.bbox.height, 1)
        guard faceWidth > 40 else { return face }
        // FaceFusion crop convention: bbox centred, max-dim scaled
        // to 256/1.7 px, no rotation.
        let scale = 256.0 / (faceWidth * 1.7)
        let transform = SimilarityTransform(
            a: scale, b: 0,
            tx: 128 - face.bbox.midX * scale,
            ty: 128 - face.bbox.midY * scale)
        let crop = Self.warp(source: frame, transform: transform,
                             width: 256, height: 256)
        do {
            let input = try Self.bgrMultiArray(from: crop) {
                (Float($0) / 255.0 - 0.5) / 0.5
            }
            let provider = try MLDictionaryFeatureProvider(
                dictionary: ["input": MLFeatureValue(multiArray: input)])
            let output = try hrffa.prediction(from: provider)
            guard let array = output.featureValue(for: "landmarks")?.multiArrayValue else {
                hrffaDisabled = true
                return face
            }
            let values = Self.values(of: array)
            guard values.count >= 68 * 2,
                  values.prefix(68 * 2).allSatisfy({ $0.isFinite }) else {
                hrffaDisabled = true
                return face
            }
            // Normalized [0,1] crop points -> frame coordinates.
            let points: [CGPoint] = (0..<68).map { index in
                let cropPoint = CGPoint(x: CGFloat(values[index * 2]) * 256,
                                        y: CGFloat(values[index * 2 + 1]) * 256)
                return CGPoint(x: (cropPoint.x - transform.tx) / scale,
                               y: (cropPoint.y - transform.ty) / scale)
            }
            func mean(_ range: Range<Int>) -> CGPoint {
                let slice = points[range]
                return CGPoint(
                    x: slice.reduce(0) { $0 + $1.x } / CGFloat(slice.count),
                    y: slice.reduce(0) { $0 + $1.y } / CGFloat(slice.count))
            }
            let derived = [mean(36..<42), mean(42..<48), points[30],
                           points[48], points[54]]
            // Plausibility gate (HRFFA has no confidence score):
            // ordered eyes/nose/mouth, sane eye distance, and the
            // derived centre must agree with the detector bbox.
            let eyeDistance = hypot(derived[1].x - derived[0].x,
                                    derived[1].y - derived[0].y)
            let derivedCenter = CGPoint(
                x: derived.reduce(0) { $0 + $1.x } / 5,
                y: derived.reduce(0) { $0 + $1.y } / 5)
            let centerOffset = hypot(derivedCenter.x - face.bbox.midX,
                                     derivedCenter.y - face.bbox.midY)
            guard derived[0].y < derived[2].y,
                  derived[2].y < min(derived[3].y, derived[4].y),
                  eyeDistance > 0.15 * faceWidth,
                  centerOffset < 0.35 * faceWidth else {
                return face
            }
            return FaceDetection(bbox: face.bbox, keypoints: derived,
                                 score: face.score,
                                 method: face.method + "+HRFFA")
        } catch {
            hrffaDisabled = true
            return face
        }
    }

    /// ROI re-detection around the predicted face position when
    /// full-frame detection fails during motion. The crop is
    /// upscaled to 640 so a motion-blurred face gets more pixels;
    /// results are accepted only near the prediction.
    private func roiDetect(frame: CVPixelBuffer,
                           predicted: FaceDetection) -> [FaceDetection] {
        let faceWidth = max(predicted.bbox.width, 1)
        let center = CGPoint(x: predicted.bbox.midX + faceVelocity.dx,
                             y: predicted.bbox.midY + faceVelocity.dy)
        let scale = 640.0 / (faceWidth * 1.8)
        let transform = SimilarityTransform(
            a: scale, b: 0,
            tx: 320 - center.x * scale,
            ty: 320 - center.y * scale)
        let canvas = Self.warp(source: frame, transform: transform,
                               width: 640, height: 640)
        var found = Self.visionDetect(frame: canvas)
        if found.isEmpty, scrfd != nil {
            found = (try? detectSCRFD(frame: canvas, threshold: 0.4)) ?? []
        }
        let mapped = Self.mapBack(found, through: transform.inverse, suffix: "roi")
        return mapped.filter {
            hypot($0.bbox.midX - center.x, $0.bbox.midY - center.y)
                < 0.35 * faceWidth
        }
    }

    private func gpenEnhance(values: [Float]) throws -> [Float] {
        guard let gpen else { throw PipelineError.modelMissing("gpen_bfr_256.mlmodelc") }
        let input = try Self.multiArray(fromPlanarRGB: values, size: 256) { ($0 - 0.5) / 0.5 }
        let provider = try MLDictionaryFeatureProvider(
            dictionary: ["input": MLFeatureValue(multiArray: input)])
        let output = try gpen.prediction(from: provider)
        guard let array = output.featureValue(for: "output")?.multiArrayValue else {
            throw PipelineError.processingFailed("gpen output must be named output")
        }
        let raw = Self.values(of: array)
        guard raw.count >= 3 * 256 * 256, raw.allSatisfy({ $0.isFinite }) else {
            throw PipelineError.processingFailed("gpen produced invalid output")
        }
        return Array(raw.prefix(3 * 256 * 256)).map { min(1, max(0, $0 * 0.5 + 0.5)) }
    }

    /// Blend the enhancer in at ~50%, tapered at the crop edge and
    /// reduced over eyes/mouth where restorers drift identity most.
    private static func blendEnhancer(swapped: [Float], enhanced: [Float], size: Int, weight baseWeight: Float = 0.5) -> [Float] {
        let plane = size * size
        var result = swapped
        for y in 0..<size {
            let ny = (Float(y) - Float(size) / 2) / (Float(size) * 0.46)
            let eyeBand = y > size * 32 / 100 && y < size * 48 / 100
            let mouthBand = y > size * 66 / 100 && y < size * 84 / 100
            for x in 0..<size {
                let nx = (Float(x) - Float(size) / 2) / (Float(size) * 0.42)
                let r2 = nx * nx + ny * ny
                guard r2 < 1 else { continue }
                var weight = baseWeight * min(1, max(0, (1 - sqrt(r2)) / 0.3))
                if eyeBand || mouthBand { weight *= 0.5 }
                let index = y * size + x
                for channel in 0..<3 {
                    let i = channel * plane + index
                    result[i] = result[i] * (1 - weight) + enhanced[i] * weight
                }
            }
        }
        return result
    }

    private static func boxBlurSingleChannel(_ values: [Float], size: Int,
                                             radius: Int, passes: Int) -> [Float] {
        var current = values
        for _ in 0..<passes {
            var horizontal = current
            for y in 0..<size {
                for x in 0..<size {
                    var sum: Float = 0
                    for dx in -radius...radius {
                        sum += current[y * size + min(size - 1, max(0, x + dx))]
                    }
                    horizontal[y * size + x] = sum / Float(2 * radius + 1)
                }
            }
            var blurred = horizontal
            for y in 0..<size {
                for x in 0..<size {
                    var sum: Float = 0
                    for dy in -radius...radius {
                        sum += horizontal[min(size - 1, max(0, y + dy)) * size + x]
                    }
                    blurred[y * size + x] = sum / Float(2 * radius + 1)
                }
            }
            current = blurred
        }
        return current
    }

    /// Min filter (erosion of alpha): expands the occlusion veto
    /// by `radius` px so the mask edge sits inside the occluder.
    private static func minFilterSingleChannel(_ values: [Float], size: Int,
                                               radius: Int) -> [Float] {
        var result = values
        for y in 0..<size {
            for x in 0..<size {
                var minimum = values[y * size + x]
                for dy in -radius...radius {
                    let sy = min(size - 1, max(0, y + dy))
                    for dx in -radius...radius {
                        let sx = min(size - 1, max(0, x + dx))
                        minimum = min(minimum, values[sy * size + sx])
                    }
                }
                result[y * size + x] = minimum
            }
        }
        return result
    }

    // MARK: - Detection (Apple Vision first, SCRFD backup, manual last resort)

    /// Face identification that does not depend on any single detector.
    ///
    /// Order matters and was chosen from local tests: a frame-filling
    /// face scores ~0.04 on a direct SCRFD pass but 0.81-0.85 shrunk
    /// into padding, while a low-threshold padded pass on an upside-down
    /// face can return a bogus 0.22 "face" before rotation is tried.
    /// So: Vision direct, SCRFD direct, padded retries at honest
    /// thresholds, rotated retries, and only then the desperate
    /// low-threshold pass. The source photo additionally gets a manual
    /// all-face fallback so Run never refuses Eli's photo outright.
    func detectWithFallbacks(frame: CVPixelBuffer,
                             exhaustive: Bool = true,
                             allowManual: Bool = false) throws -> [FaceDetection] {
        let vision = Self.visionDetect(frame: frame)
        if !vision.isEmpty {
            // Vision decides a face exists (it fixed identification);
            // SCRFD's five keypoints are the ones inswapper alignment
            // was trained with, so prefer them when SCRFD agrees with
            // Vision about where the face is. Disagreement or a miss
            // keeps Vision, so identification cannot regress.
            if scrfd != nil,
               let visionFace = vision.max(by: {
                   $0.bbox.width * $0.bbox.height < $1.bbox.width * $1.bbox.height
               }),
               let scrfdFaces = try? detectSCRFD(frame: frame),
               let match = scrfdFaces.max(by: {
                   Self.iou($0.bbox, visionFace.bbox) < Self.iou($1.bbox, visionFace.bbox)
               }),
               Self.iou(match.bbox, visionFace.bbox) > 0.25,
               Self.isUsable(match) {
                return [match]
            }
            return vision
        }

        if scrfd != nil {
            let direct = try detectSCRFD(frame: frame)
            if !direct.isEmpty { return direct }
        }

        let padded = try paddedDetect(
            frame: frame,
            scales: [(0.55, 0.4), (0.4, 0.3), (0.7, 0.25)])
        if !padded.isEmpty { return padded }

        if exhaustive {
            let rotated = try rotatedDetect(frame: frame)
            if !rotated.isEmpty { return rotated }

            if scrfd != nil {
                let desperate = try paddedDetect(frame: frame, scales: [(0.5, 0.1)])
                if !desperate.isEmpty { return desperate }
            }
        }

        if allowManual {
            return [Self.manualAllFace(frame: frame)]
        }
        return []
    }

    private static func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        guard !inter.isNull, inter.width > 0, inter.height > 0 else { return 0 }
        let union = a.width * a.height + b.width * b.height - inter.width * inter.height
        return union > 0 ? (inter.width * inter.height) / union : 0
    }

    /// Shrink-into-padded-canvas retries (Vision, then SCRFD) for faces
    /// that fill the whole frame with no margin around them.
    private func paddedDetect(frame: CVPixelBuffer,
                              scales: [(CGFloat, Float)]) throws -> [FaceDetection] {
        let width = CVPixelBufferGetWidth(frame)
        let height = CVPixelBufferGetHeight(frame)
        for (scale, threshold) in scales {
            let transform = SimilarityTransform(
                a: scale, b: 0,
                tx: (CGFloat(width) - CGFloat(width) * scale) / 2,
                ty: (CGFloat(height) - CGFloat(height) * scale) / 2)
            let canvas = Self.warp(source: frame, transform: transform,
                                   width: width, height: height)
            let vision = Self.visionDetect(frame: canvas)
            if !vision.isEmpty {
                return Self.mapBack(vision, through: transform.inverse, suffix: "padded")
            }
            if scrfd != nil {
                let found = try detectSCRFD(frame: canvas, threshold: threshold)
                if !found.isEmpty {
                    return Self.mapBack(found, through: transform.inverse, suffix: "padded")
                }
            }
        }
        return []
    }

    /// Sideways / upside-down retries, for photos whose orientation was
    /// lost or that are simply rotated.
    private func rotatedDetect(frame: CVPixelBuffer) throws -> [FaceDetection] {
        let width = CGFloat(CVPixelBufferGetWidth(frame))
        let height = CGFloat(CVPixelBufferGetHeight(frame))
        let rotations: [(transform: SimilarityTransform, canvasW: Int, canvasH: Int)] = [
            (SimilarityTransform(a: 0, b: 1, tx: height - 1, ty: 0),
             Int(height), Int(width)),
            (SimilarityTransform(a: -1, b: 0, tx: width - 1, ty: height - 1),
             Int(width), Int(height)),
            (SimilarityTransform(a: 0, b: -1, tx: 0, ty: width - 1),
             Int(height), Int(width)),
        ]
        for rotation in rotations {
            let canvas = Self.warp(source: frame, transform: rotation.transform,
                                   width: rotation.canvasW, height: rotation.canvasH)
            var found = Self.visionDetect(frame: canvas)
            if found.isEmpty && scrfd != nil {
                found = try detectSCRFD(frame: canvas, threshold: 0.4)
            }
            if found.isEmpty {
                found = try paddedDetect(frame: canvas,
                                         scales: [(0.55, 0.4), (0.4, 0.3)])
            }
            if !found.isEmpty {
                return Self.mapBack(found, through: rotation.transform.inverse,
                                    suffix: "rotated")
            }
        }
        return []
    }

    /// Map detections from a transformed canvas back to frame coordinates.
    private static func mapBack(_ faces: [FaceDetection],
                                through inverse: SimilarityTransform,
                                suffix: String) -> [FaceDetection] {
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
                score: face.score,
                method: "\(face.method) \(suffix)")
        }
    }

    /// Apple Vision face landmarks. This is the primary detector: it is
    /// Apple's own, runs on-device, and does not depend on the converted
    /// SCRFD CoreML model behaving.
    static func visionDetect(frame: CVPixelBuffer) -> [FaceDetection] {
        let request = VNDetectFaceLandmarksRequest()
        // Keep Vision off the GPU/Neural Engine while the swap network
        // is using them; landmark detection is cheap on CPU at the
        // capped processing size.
        request.usesCPUOnly = true
        let handler = VNImageRequestHandler(cvPixelBuffer: frame,
                                            orientation: .up,
                                            options: [:])
        do {
            try handler.perform([request])
        } catch {
            return []
        }
        let width = CGFloat(CVPixelBufferGetWidth(frame))
        let height = CGFloat(CVPixelBufferGetHeight(frame))
        let observations = request.results ?? []
        var faces: [FaceDetection] = []
        for observation in observations {
            let box = observation.boundingBox // normalized, origin bottom-left
            let bbox = CGRect(x: box.minX * width,
                              y: (1 - box.maxY) * height,
                              width: box.width * width,
                              height: box.height * height)
            guard bbox.width > 8, bbox.height > 8 else { continue }

            func convert(_ point: CGPoint) -> CGPoint {
                // Landmark points are normalized within the bounding box,
                // origin bottom-left.
                CGPoint(x: (box.minX + point.x * box.width) * width,
                        y: (1 - (box.minY + point.y * box.height)) * height)
            }
            func center(of region: VNFaceLandmarkRegion2D?) -> CGPoint? {
                guard let region, !region.normalizedPoints.isEmpty else { return nil }
                let points = region.normalizedPoints.map(convert)
                return CGPoint(x: points.reduce(0) { $0 + $1.x } / CGFloat(points.count),
                               y: points.reduce(0) { $0 + $1.y } / CGFloat(points.count))
            }

            let landmarks = observation.landmarks
            var eyePoints = [center(of: landmarks?.leftEye),
                             center(of: landmarks?.rightEye)].compactMap { $0 }
            eyePoints.sort { $0.x < $1.x }
            let nosePoint = center(of: landmarks?.nose)
            var mouthCorners: [CGPoint] = []
            if let lips = landmarks?.outerLips, !lips.normalizedPoints.isEmpty {
                let points = lips.normalizedPoints.map(convert)
                if let left = points.min(by: { $0.x < $1.x }),
                   let right = points.max(by: { $0.x < $1.x }) {
                    mouthCorners = [left, right]
                }
            }

            let keypoints: [CGPoint]
            if eyePoints.count == 2, let nosePoint, mouthCorners.count == 2 {
                keypoints = [eyePoints[0], eyePoints[1], nosePoint,
                             mouthCorners[0], mouthCorners[1]]
            } else {
                // Landmarks missing: synthesize from the bounding box
                // using typical face proportions.
                keypoints = [
                    CGPoint(x: bbox.minX + bbox.width * 0.32,
                            y: bbox.minY + bbox.height * 0.40),
                    CGPoint(x: bbox.minX + bbox.width * 0.68,
                            y: bbox.minY + bbox.height * 0.40),
                    CGPoint(x: bbox.midX,
                            y: bbox.minY + bbox.height * 0.62),
                    CGPoint(x: bbox.minX + bbox.width * 0.38,
                            y: bbox.minY + bbox.height * 0.80),
                    CGPoint(x: bbox.minX + bbox.width * 0.62,
                            y: bbox.minY + bbox.height * 0.80),
                ]
            }
            faces.append(FaceDetection(bbox: bbox,
                                       keypoints: keypoints,
                                       score: observation.confidence,
                                       method: "Apple Vision"))
        }
        return faces.sorted {
            $0.bbox.width * $0.bbox.height > $1.bbox.width * $1.bbox.height
        }
    }

    /// Last resort for a source photo that is all face: template-proportion
    /// keypoints across the whole image. Locally these land within ~3 px
    /// of SCRFD's keypoints on a 112x112 all-face photo.
    static func manualAllFace(frame: CVPixelBuffer) -> FaceDetection {
        let width = CGFloat(CVPixelBufferGetWidth(frame))
        let height = CGFloat(CVPixelBufferGetHeight(frame))
        let keypoints = arcFaceTemplate112.map {
            CGPoint(x: $0.x / 112 * width, y: $0.y / 112 * height)
        }
        return FaceDetection(
            bbox: CGRect(x: width * 0.05, y: height * 0.02,
                         width: width * 0.9, height: height * 0.96),
            keypoints: keypoints,
            score: 0,
            method: "all-face fallback")
    }

    /// Quick Vision-only check used when the source photo is picked, so
    /// Eli sees "face found" immediately instead of after tapping Run.
    static func quickSourceFaceCheck(image: UIImage) -> Bool {
        guard let buffer = pixelBuffer(from: image) else { return false }
        if !visionDetect(frame: buffer).isEmpty { return true }
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        for scale in [CGFloat(0.55), CGFloat(0.4)] {
            let transform = SimilarityTransform(
                a: scale, b: 0,
                tx: (CGFloat(width) - CGFloat(width) * scale) / 2,
                ty: (CGFloat(height) - CGFloat(height) * scale) / 2)
            let canvas = warp(source: buffer, transform: transform,
                              width: width, height: height)
            if !visionDetect(frame: canvas).isEmpty { return true }
        }
        return false
    }

    func detectSCRFD(frame: CVPixelBuffer, threshold: Float = 0.5) throws -> [FaceDetection] {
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
                score: scores[i], method: "SCRFD"))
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

    static func alignmentTransform(keypoints: [CGPoint], size: Int,
                                   useArcFace128: Bool = false) -> SimilarityTransform {
        let template: [CGPoint]
        if useArcFace128 {
            template = arcFace128TemplateNormalized.map {
                CGPoint(x: $0.x * CGFloat(size), y: $0.y * CGFloat(size))
            }
        } else {
            let scale = CGFloat(size) / 112.0
            template = arcFaceTemplate112.map { CGPoint(x: $0.x * scale, y: $0.y * scale) }
        }
        return SimilarityTransform.estimate(src: keypoints, dst: template)
    }

    func align(frame: CVPixelBuffer, keypoints: [CGPoint], size: Int,
               useArcFace128: Bool = false) -> CVPixelBuffer {
        Self.warp(source: frame,
                  transform: Self.alignmentTransform(keypoints: keypoints, size: size,
                                                     useArcFace128: useArcFace128),
                  width: size, height: size)
    }

    // MARK: - ArcFace embedding

    func embedding(forAligned112 aligned: CVPixelBuffer) throws -> [Float] {
        // Flip test-time augmentation: average the embedding of the
        // aligned face and its mirror. A steadier identity vector is
        // the cheapest identity-quality win available.
        let first = try embeddingOnce(forAligned112: aligned)
        let flipped = Self.flipHorizontal(aligned)
        guard let second = try? embeddingOnce(forAligned112: flipped) else {
            return first
        }
        var averaged = zip(first, second).map { ($0 + $1) / 2 }
        let norm = sqrt(averaged.reduce(Float(0)) { $0 + $1 * $1 })
        if norm.isFinite, norm > 0 {
            averaged = averaged.map { $0 / norm }
        }
        return averaged
    }

    private func embeddingOnce(forAligned112 aligned: CVPixelBuffer) throws -> [Float] {
        guard let arcFace else { throw PipelineError.modelMissing("ArcFace.mlmodelc") }
        let input = try Self.multiArray(from: aligned) { (Float($0) - 127.5) / 127.5 }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["input": MLFeatureValue(multiArray: input)])
        let output = try arcFace.prediction(from: provider)
        guard let array = output.featureValue(for: "embedding")?.multiArrayValue else {
            throw PipelineError.processingFailed("ArcFace output must be named embedding")
        }
        let values = Self.values(of: array)
        guard values.count == 512 else {
            throw PipelineError.processingFailed("ArcFace embedding must be 512-d, got \(values.count)")
        }
        let norm = sqrt(values.reduce(Float(0)) { $0 + $1 * $1 })
        guard norm.isFinite, norm > 0 else {
            throw PipelineError.processingFailed("ArcFace produced an invalid embedding")
        }
        return values.map { $0 / norm }
    }

    // MARK: - inswapper_128

    func swap(aligned: CVPixelBuffer, sourceEmbedding: [Float], size: Int = 128) throws -> CVPixelBuffer {
        if size == 256 {
            // Pixel boost: split the 256 aligned face into four
            // polyphase 128 sub-images (even/odd rows and columns),
            // swap each, and interleave back to 256. Each pass sees
            // the whole face, so identity/alignment hold, but the
            // result carries twice the detail of a 128 swap.
            var phases: [[Float]] = []
            for dy in 0..<2 {
                for dx in 0..<2 {
                    let phase = Self.implode(aligned, dx: dx, dy: dy)
                    phases.append(try swapOnce(aligned: phase, sourceEmbedding: sourceEmbedding))
                }
            }
            var values = [Float](repeating: 0, count: 3 * 256 * 256)
            for channel in 0..<3 {
                for y in 0..<128 {
                    for x in 0..<128 {
                        for dy in 0..<2 {
                            for dx in 0..<2 {
                                let phase = phases[dy * 2 + dx]
                                values[channel * 256 * 256 + (y * 2 + dy) * 256 + (x * 2 + dx)] =
                                    phase[channel * 128 * 128 + y * 128 + x]
                            }
                        }
                    }
                }
            }
            let enhanced = enhance(swapped: values, alignedTarget: aligned, size: 256)
            return Self.pixelBuffer(fromPlanarRGB: enhanced, size: 256)
        }
        // Flip TTA: swap the aligned face and its mirror, flip the
        // mirror result back, average. Cancels one-sided artifacts
        // (the "adds features" look) and steadies identity.
        var values = try swapOnce(aligned: aligned, sourceEmbedding: sourceEmbedding)
        if let mirrored = try? swapOnce(aligned: Self.flipHorizontal(aligned),
                                        sourceEmbedding: sourceEmbedding) {
            let size = 128
            let plane = size * size
            for channel in 0..<3 {
                for y in 0..<size {
                    for x in 0..<size {
                        let index = channel * plane + y * size + x
                        let mirrorIndex = channel * plane + y * size + (size - 1 - x)
                        values[index] = (values[index] + mirrored[mirrorIndex]) / 2
                    }
                }
            }
        }
        let enhanced = enhance(swapped: values, alignedTarget: aligned, size: 128)
        return Self.pixelBuffer(fromPlanarRGB: enhanced, size: 128)
    }

    private func swapOnce(aligned: CVPixelBuffer,
                          sourceEmbedding: [Float]) throws -> [Float] {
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
        let values = Self.values(of: array)
        guard values.count >= 3 * 128 * 128 else {
            throw PipelineError.processingFailed(
                "inswapper_128 output has \(values.count) values, expected \(3 * 128 * 128)")
        }
        // Normalize to 0...1 regardless of converter output range.
        let scale: Float = (values.max() ?? 0) > 1.5 ? 1 / 255 : 1
        return Array(values.prefix(3 * 128 * 128)).map { min(1, max(0, $0 * scale)) }
    }

    /// Sharpness + color match for the raw 128px swap, which Eli
    /// rightly called very blurry:
    /// 1. Color: match the swapped face's per-channel mean/contrast to
    ///    the target face it replaces, so it sits in the scene light.
    /// 2. Detail transfer: add the target face's high-frequency detail
    ///    (skin texture, pores, expression lines) back onto the swap.
    /// 3. Unsharp mask on the swap itself.
    /// All in 0...1 planar RGB.
    private func enhance(swapped: [Float],
                         alignedTarget: CVPixelBuffer,
                         size: Int,
                         colorBlend: Float = 0.7,
                         detailStrength: Float = 0.55,
                         unsharpStrength: Float = 0.9,
                         occlusionMask: [Float]? = nil,
                         mouthCenterYFraction: Float = 0.82) -> [Float] {
        let plane = size * size
        guard swapped.count >= 3 * plane,
              let target = Self.planarRGB(from: alignedTarget, size: size) else {
            return swapped
        }
        var result = swapped

        // Central ellipse weights for colour statistics, multiplied
        // by XSeg alpha (build 22): a hand/object in front of the
        // face used to contaminate the stats and pump the whole
        // face's brightness/hue in and out as it moved — a main
        // phasing cause. Vetoed pixels no longer count.
        func maskWeight(x: Int, y: Int) -> Float {
            let nx = (Float(x) - Float(size) / 2) / (Float(size) * 0.38)
            let ny = (Float(y) - Float(size) / 2) / (Float(size) * 0.44)
            guard nx * nx + ny * ny < 1 else { return 0 }
            if let occlusionMask, occlusionMask.count >= plane {
                return occlusionMask[y * size + x]
            }
            return 1
        }
        // Occluded fraction of the ellipse: freeze colour EMA
        // updates while a hand covers much of the face.
        var ellipsePixels: Float = 0
        var visiblePixels: Float = 0
        for y in 0..<size {
            for x in 0..<size {
                let nx = (Float(x) - Float(size) / 2) / (Float(size) * 0.38)
                let ny = (Float(y) - Float(size) / 2) / (Float(size) * 0.44)
                if nx * nx + ny * ny < 1 {
                    ellipsePixels += 1
                    visiblePixels += maskWeight(x: x, y: y)
                }
            }
        }
        let occludedFraction = ellipsePixels > 0
            ? 1 - visiblePixels / ellipsePixels : 0
        let freezeColor = occludedFraction > 0.12
        if colorGainEMA == nil {
            colorGainEMA = [1, 1, 1]
            colorTargetMeanEMA = [0, 0, 0]
            colorSwappedMeanEMA = [0, 0, 0]
        }
        for channel in 0..<3 {
            var weightSum: Float = 0
            var swappedMean: Float = 0
            var targetMean: Float = 0
            for y in 0..<size {
                for x in 0..<size {
                    let weight = maskWeight(x: x, y: y)
                    guard weight > 0 else { continue }
                    let index = channel * plane + y * size + x
                    weightSum += weight
                    swappedMean += result[index] * weight
                    targetMean += target[index] * weight
                }
            }
            guard weightSum > 0 else { continue }
            swappedMean /= weightSum
            targetMean /= weightSum
            var swappedVar: Float = 0
            var targetVar: Float = 0
            for y in 0..<size {
                for x in 0..<size {
                    let weight = maskWeight(x: x, y: y)
                    guard weight > 0 else { continue }
                    let index = channel * plane + y * size + x
                    swappedVar += (result[index] - swappedMean) * (result[index] - swappedMean) * weight
                    targetVar += (target[index] - targetMean) * (target[index] - targetMean) * weight
                }
            }
            let swappedStd = sqrt(swappedVar / weightSum)
            let targetStd = sqrt(targetVar / weightSum)
            var gain = swappedStd > 0.001
                ? min(1.15, max(0.88, targetStd / swappedStd)) : 1
            // EMA + slew-limit every colour parameter (build 22):
            // recomputing from scratch each frame let expression,
            // head turns and occluders pulse brightness/contrast.
            if !freezeColor {
                let alpha: Float = 0.08
                colorGainEMA![channel] += (gain - colorGainEMA![channel]) * alpha
                colorTargetMeanEMA![channel] +=
                    (targetMean - colorTargetMeanEMA![channel]) * alpha
                colorSwappedMeanEMA![channel] +=
                    (swappedMean - colorSwappedMeanEMA![channel]) * alpha
            }
            if colorTargetMeanEMA![channel] == 0 && freezeColor {
                colorTargetMeanEMA![channel] = targetMean
                colorSwappedMeanEMA![channel] = swappedMean
                colorGainEMA![channel] = gain
            }
            gain = colorGainEMA![channel]
            let smoothedTargetMean = colorTargetMeanEMA![channel]
            let smoothedSwappedMean = colorSwappedMeanEMA![channel]
            // Blend the correction partially so identity color is not erased.
            for index in (channel * plane)..<((channel + 1) * plane) {
                let corrected = (result[index] - smoothedSwappedMean) * gain
                    + smoothedTargetMean
                result[index] = result[index] * (1 - colorBlend) + corrected * colorBlend
            }
        }

        let blurredSwapped = Self.boxBlur(result, size: size, radius: 2)
        let blurredTarget = Self.boxBlur(target, size: size, radius: 2)
        for index in result.indices {
            let unsharp = (result[index] - blurredSwapped[index]) * unsharpStrength
            let detail = (target[index] - blurredTarget[index]) * detailStrength
            result[index] = min(1, max(0, result[index] + unsharp + detail))
        }

        // Mouth occlusion: when the mouth is open or food/a hand is in
        // front of it, the swapped face must not phase through. Dark
        // interior pixels inside the mouth ellipse (open mouth, food,
        // utensils) keep the original target pixels; the lips around
        // them still swap. Skin luminance is estimated from the
        // central face mask.
        var skinLuminance: Float = 0
        var skinCount: Float = 0
        for y in 0..<size {
            for x in 0..<size where maskWeight(x: x, y: y) > 0 {
                let index = y * size + x
                let weight = maskWeight(x: x, y: y)
                skinLuminance += (0.299 * target[index]
                    + 0.587 * target[plane + index]
                    + 0.114 * target[2 * plane + index]) * weight
                skinCount += weight
            }
        }
        if skinCount > 0 {
            skinLuminance /= skinCount
            // EMA the skin reference so the mouth-preserve
            // threshold cannot flip as occluders move (build 22).
            if let previousSkin = skinLuminanceEMA, !freezeColor {
                skinLuminance = previousSkin * 0.92 + skinLuminance * 0.08
            }
            skinLuminanceEMA = skinLuminance
            let mouthCenterX = Float(size) * 0.5
            // Build 22: arcface_128 mouth sits at y=0.72 of the
            // crop, not 0.82 (that was the 112 template — preserve
            // was landing on the chin and flipping there).
            let mouthCenterY = Float(size) * mouthCenterYFraction
            let mouthRadiusX = Float(size) * 0.17
            let mouthRadiusY = Float(size) * 0.11
            for y in 0..<size {
                for x in 0..<size {
                    let nx = (Float(x) - mouthCenterX) / mouthRadiusX
                    let ny = (Float(y) - mouthCenterY) / mouthRadiusY
                    let r2 = nx * nx + ny * ny
                    guard r2 < 1 else { continue }
                    let index = y * size + x
                    let luminance = 0.299 * target[index]
                        + 0.587 * target[plane + index]
                        + 0.114 * target[2 * plane + index]
                    // Dark interior or saturated occluder, with
                    // SOFT ramps (build 22): the old hard threshold
                    // flipped pixels 0 <-> 0.88 original weight in
                    // one frame as luminance crossed the line.
                    let maxChannel = max(target[index], target[plane + index], target[2 * plane + index])
                    let minChannel = min(target[index], target[plane + index], target[2 * plane + index])
                    let ratio = skinLuminance > 0.001
                        ? luminance / skinLuminance : 1
                    let darkT = min(1, max(0, (0.65 - ratio) / 0.20))
                    let satT = min(1, max(0, ((maxChannel - minChannel) - 0.25) / 0.20))
                    let preserve = max(darkT * darkT * (3 - 2 * darkT),
                                       satT * satT * (3 - 2 * satT))
                    guard preserve > 0.01 else { continue }
                    let weight = min(1, max(0, (1 - sqrt(r2)) / 0.35)) * 0.75 * preserve
                    for channel in 0..<3 {
                        let channelIndex = channel * plane + index
                        result[channelIndex] = result[channelIndex] * (1 - weight)
                            + target[channelIndex] * weight
                    }
                }
            }
        }
        return result
    }

    /// Separable box blur over planar RGB.
    private static func boxBlur(_ values: [Float], size: Int, radius: Int) -> [Float] {
        let plane = size * size
        var horizontal = values
        var blurred = values
        for channel in 0..<3 {
            let base = channel * plane
            for y in 0..<size {
                for x in 0..<size {
                    var sum: Float = 0
                    var count: Float = 0
                    for dx in -radius...radius {
                        let sx = min(size - 1, max(0, x + dx))
                        sum += values[base + y * size + sx]
                        count += 1
                    }
                    horizontal[base + y * size + x] = sum / count
                }
            }
            for y in 0..<size {
                for x in 0..<size {
                    var sum: Float = 0
                    var count: Float = 0
                    for dy in -radius...radius {
                        let sy = min(size - 1, max(0, y + dy))
                        sum += horizontal[base + sy * size + x]
                        count += 1
                    }
                    blurred[base + y * size + x] = sum / count
                }
            }
        }
        return blurred
    }

    /// BGRA buffer -> planar RGB floats in 0...1 (top-left size x size).
    private static func planarRGB(from buffer: CVPixelBuffer, size: Int) -> [Float]? {
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        guard width >= size, height >= size else { return nil }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        let plane = size * size
        var values = [Float](repeating: 0, count: 3 * plane)
        for y in 0..<size {
            let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
            for x in 0..<size {
                let offset = x * 4
                let index = y * size + x
                values[index] = Float(row[offset + 2]) / 255          // R
                values[plane + index] = Float(row[offset + 1]) / 255  // G
                values[2 * plane + index] = Float(row[offset]) / 255  // B
            }
        }
        return values
    }

    /// One polyphase sub-image of a 256 buffer: pixels (2x+dx, 2y+dy)
    /// as a 128 buffer, for pixel-boost swapping.
    private static func implode(_ source: CVPixelBuffer, dx: Int, dy: Int) -> CVPixelBuffer {
        let result = makePixelBuffer(width: 128, height: 128)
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
        for y in 0..<128 {
            let srcRow = src.advanced(by: (y * 2 + dy) * srcStride).assumingMemoryBound(to: UInt8.self)
            let dstRow = dst.advanced(by: y * dstStride).assumingMemoryBound(to: UInt8.self)
            for x in 0..<128 {
                let srcOffset = (x * 2 + dx) * 4
                let dstOffset = x * 4
                dstRow[dstOffset] = srcRow[srcOffset]
                dstRow[dstOffset + 1] = srcRow[srcOffset + 1]
                dstRow[dstOffset + 2] = srcRow[srcOffset + 2]
                dstRow[dstOffset + 3] = srcRow[srcOffset + 3]
            }
        }
        return result
    }

    /// Horizontally flipped copy of a BGRA buffer.
    private static func flipHorizontal(_ source: CVPixelBuffer) -> CVPixelBuffer {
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
            let srcRow = src.advanced(by: y * srcStride).assumingMemoryBound(to: UInt8.self)
            let dstRow = dst.advanced(by: y * dstStride).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width {
                let srcOffset = x * 4
                let dstOffset = (width - 1 - x) * 4
                dstRow[dstOffset] = srcRow[srcOffset]
                dstRow[dstOffset + 1] = srcRow[srcOffset + 1]
                dstRow[dstOffset + 2] = srcRow[srcOffset + 2]
                dstRow[dstOffset + 3] = srcRow[srcOffset + 3]
            }
        }
        return result
    }

    // MARK: - Paste back with feathered elliptical mask

    func paste(swapped: CVPixelBuffer, into frame: CVPixelBuffer,
               transform: SimilarityTransform,
               occlusionMask: [Float]? = nil,
               feather: CGFloat = 0.18) -> CVPixelBuffer {
        let width = CVPixelBufferGetWidth(frame)
        let height = CVPixelBufferGetHeight(frame)
        let result = Self.copy(of: frame)
        let inverse = transform.inverse
        let size = CGFloat(CVPixelBufferGetWidth(swapped))

        let scaleMagnitude = hypot(transform.a, transform.b)
        guard scaleMagnitude.isFinite, scaleMagnitude > 0.001, scaleMagnitude < 100 else {
            return result
        }
        let corners = [CGPoint(x: 0, y: 0), CGPoint(x: size, y: 0),
                       CGPoint(x: 0, y: size), CGPoint(x: size, y: size)]
            .map { inverse.apply($0) }
        // Clamp in CGFloat first: converting a huge corner straight to
        // Int traps and closes the app.
        func clampedInt(_ value: CGFloat, _ upper: Int) -> Int {
            guard value.isFinite else { return 0 }
            return Int(min(max(value, 0), CGFloat(upper)))
        }
        let minX = clampedInt(floor(corners.map(\.x).min() ?? 0), width - 1)
        let maxX = clampedInt(ceil(corners.map(\.x).max() ?? 0), width - 1)
        let minY = clampedInt(floor(corners.map(\.y).min() ?? 0), height - 1)
        let maxY = clampedInt(ceil(corners.map(\.y).max() ?? 0), height - 1)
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
        // Tighter than build 13: a wide ellipse pastes hairline and
        // background features that read as "added features".
        let radiusX = size * 0.38
        let radiusY = size * 0.44

        for y in minY...maxY {
            let dstRow = dstBase.advanced(by: y * dstStride).assumingMemoryBound(to: UInt8.self)
            for x in minX...maxX {
                let p = transform.apply(CGPoint(x: CGFloat(x), y: CGFloat(y)))
                guard p.x >= 0, p.y >= 0, p.x < size, p.y < size else { continue }
                let nx = (p.x - center) / radiusX
                let ny = (p.y - center) / radiusY
                let r = sqrt(nx * nx + ny * ny)
                guard r < 1 else { continue }
                var alpha = min(1, max(0, (1 - r) / feather))
                // XSeg occlusion veto: alpha = min(box/ellipse, xseg),
                // sampled bilinearly in aligned-crop space.
                if let occlusionMask {
                    let maskSize = Int(size)
                    if occlusionMask.count >= maskSize * maskSize {
                        let mx = min(max(p.x, 0), size - 1)
                        let my = min(max(p.y, 0), size - 1)
                        let x0 = Int(mx), y0 = Int(my)
                        let x1 = min(maskSize - 1, x0 + 1)
                        let y1 = min(maskSize - 1, y0 + 1)
                        let fx = mx - CGFloat(x0), fy = my - CGFloat(y0)
                        let top = CGFloat(occlusionMask[y0 * maskSize + x0]) * (1 - fx)
                            + CGFloat(occlusionMask[y0 * maskSize + x1]) * fx
                        let bottom = CGFloat(occlusionMask[y1 * maskSize + x0]) * (1 - fx)
                            + CGFloat(occlusionMask[y1 * maskSize + x1]) * fx
                        alpha = min(alpha, top * (1 - fy) + bottom * fy)
                    }
                }
                guard alpha > 0.001 else { continue }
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
        let safeWidth = min(max(width, 2), 4096)
        let safeHeight = min(max(height, 2), 4096)
        var buffer: CVPixelBuffer?
        let attributes: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
        ]
        CVPixelBufferCreate(kCFAllocatorDefault, safeWidth, safeHeight,
                            kCVPixelFormatType_32BGRA, attributes as CFDictionary, &buffer)
        if let buffer { return buffer }
        // Allocation failure must surface as a visible writer error,
        // not a force-unwrap crash that closes the app.
        var fallback: CVPixelBuffer?
        CVPixelBufferCreate(kCFAllocatorDefault, 2, 2,
                            kCVPixelFormatType_32BGRA, attributes as CFDictionary, &fallback)
        return fallback!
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
        // Bake EXIF orientation into the pixels so keypoints match the
        // image as displayed.
        // Cap at 1024 px on the long side: image.size is in points, so
        // a scale-3 thumbnail can otherwise become a 3072px buffer.
        let pixelWidth = image.size.width * image.scale
        let pixelHeight = image.size.height * image.scale
        let downscale = min(1, 1024 / max(pixelWidth, pixelHeight, 1))
        let targetSize = CGSize(width: image.size.width * downscale,
                                height: image.size.height * downscale)
        let format = UIGraphicsImageRendererFormat()
        format.scale = image.scale
        format.opaque = true
        let renderer = UIGraphicsImageRenderer(size: targetSize, format: format)
        let flattened = renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: targetSize))
        }
        guard let cgImage = flattened.cgImage else { return nil }
        let width = cgImage.width
        let height = cgImage.height
        guard width > 0, height > 0 else { return nil }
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
        // Core Graphics' origin is bottom-left; without this flip the
        // pixel buffer (read top row first) holds an upside-down face,
        // which no detector can see. Draw via UIKit with the flip, the
        // standard UIImage -> CVPixelBuffer recipe.
        context.translateBy(x: 0, y: CGFloat(height))
        context.scaleBy(x: 1, y: -1)
        UIGraphicsPushContext(context)
        flattened.draw(in: CGRect(x: 0, y: 0, width: width, height: height))
        UIGraphicsPopContext()
        return buffer
    }

    /// Warp `source` into a new buffer; `transform` maps source points to destination points.
    static func warp(source: CVPixelBuffer, transform: SimilarityTransform, width: Int, height: Int) -> CVPixelBuffer {
        warp(source: source,
             affine: AffineTransform(a: transform.a, b: transform.b,
                                     c: -transform.b, d: transform.a,
                                     tx: transform.tx, ty: transform.ty),
             width: width, height: height)
    }

    /// Warp `source` into a new buffer; `affine` maps source points to destination points.
    static func warp(source: CVPixelBuffer, affine: AffineTransform, width: Int, height: Int) -> CVPixelBuffer {
        let result = makePixelBuffer(width: width, height: height)
        let inverse = affine.inverse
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
        // When a large face is downsampled into the 256 crop, a
        // single bilinear tap aliases and shimmers in motion.
        // Supersample 2x2 for small outputs (aligned crops) only;
        // full-frame warps keep the cheap path.
        let step = hypot(inverse.a, inverse.b)
        let supersample = width <= 512 && height <= 512 && step > 1.4
        for y in 0..<height {
            let dstRow = dstBase.advanced(by: y * dstStride).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width {
                let p = inverse.apply(CGPoint(x: CGFloat(x), y: CGFloat(y)))
                let offset = x * 4
                if p.x < 0 || p.y < 0 || p.x > CGFloat(srcW - 1) || p.y > CGFloat(srcH - 1) {
                    dstRow[offset] = 0; dstRow[offset + 1] = 0
                    dstRow[offset + 2] = 0; dstRow[offset + 3] = 255
                } else {
                    let sample: [CGFloat]
                    if supersample {
                        var acc: [CGFloat] = [0, 0, 0]
                        for oy in [-0.25, 0.25] {
                            for ox in [-0.25, 0.25] {
                                let q = CGPoint(
                                    x: p.x + inverse.a * ox + inverse.c * oy,
                                    y: p.y + inverse.b * ox + inverse.d * oy)
                                let tap = bilinear(base: srcBase, stride: srcStride,
                                                   width: srcW, height: srcH,
                                                   x: q.x, y: q.y)
                                for channel in 0..<3 { acc[channel] += tap[channel] * 0.25 }
                            }
                        }
                        sample = acc
                    } else {
                        sample = bilinear(base: srcBase, stride: srcStride,
                                          width: srcW, height: srcH, x: p.x, y: p.y)
                    }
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
        let safeX = x.isFinite ? min(max(x, 0), CGFloat(width - 1)) : 0
        let safeY = y.isFinite ? min(max(y, 0), CGFloat(height - 1)) : 0
        let x = safeX
        let y = safeY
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

    /// BGRA buffer -> NCHW BGR MLMultiArray (HRFFA input contract).
    static func bgrMultiArray(from buffer: CVPixelBuffer,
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
                pointer[index] = normalize(row[offset])                        // B
                pointer[channelStride + index] = normalize(row[offset + 1])   // G
                pointer[2 * channelStride + index] = normalize(row[offset + 2]) // R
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

    /// Planar RGB floats -> NCHW MLMultiArray with per-value normalize.
    static func multiArray(fromPlanarRGB values: [Float], size: Int,
                           normalize: (Float) -> Float) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: [1, 3, NSNumber(value: size), NSNumber(value: size)],
                                     dataType: .float32)
        let strides = array.strides.map { $0.intValue }
        let channelStride = strides.count > 1 ? strides[1] : size * size
        let rowStride = strides.count > 2 ? strides[2] : size
        let colStride = strides.count > 3 ? strides[3] : 1
        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        let plane = size * size
        for channel in 0..<3 {
            for y in 0..<size {
                for x in 0..<size {
                    pointer[channel * channelStride + y * rowStride + x * colStride] =
                        normalize(values[channel * plane + y * size + x])
                }
            }
        }
        return array
    }

    /// BGRA buffer -> NHWC BGR MLMultiArray in [0, 1] (XSeg input).
    static func nhwcBGRArray(from buffer: CVPixelBuffer) throws -> MLMultiArray {
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let array = try MLMultiArray(
            shape: [1, NSNumber(value: height), NSNumber(value: width), 3],
            dataType: .float32)
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else {
            throw PipelineError.processingFailed("could not read pixel buffer")
        }
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        let strides = array.strides.map { $0.intValue }
        let rowStride = strides.count > 1 ? strides[1] : width * 3
        let colStride = strides.count > 2 ? strides[2] : 3
        let channelStride = strides.count > 3 ? strides[3] : 1
        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        for y in 0..<height {
            let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width {
                let offset = x * 4
                let index = y * rowStride + x * colStride
                pointer[index] = Float(row[offset]) / 255.0                    // B
                pointer[index + channelStride] = Float(row[offset + 1]) / 255.0 // G
                pointer[index + 2 * channelStride] = Float(row[offset + 2]) / 255.0 // R
            }
        }
        return array
    }

    /// Flatten an MLMultiArray to [Float] in logical row-major order,
    /// handling float16 outputs from float16-quantized models and
    /// respecting the array's strides (storage may be padded, so reading
    /// it as tightly packed would scramble scores/bboxes/keypoints).
    static func values(of array: MLMultiArray) -> [Float] {
        let shape = array.shape.map { $0.intValue }
        let strides = array.strides.map { $0.intValue }
        guard shape.count == strides.count, !shape.isEmpty,
              shape.allSatisfy({ $0 > 0 }), strides.allSatisfy({ $0 >= 0 }) else {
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
