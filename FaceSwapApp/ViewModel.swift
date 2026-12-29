import Foundation
import Photos
import UIKit

@MainActor
final class ViewModel: ObservableObject {
    @Published var sourceImage: UIImage?
    @Published var videoURL: URL?
    @Published var progress: Double = 0
    @Published var isRunning = false
    @Published var errorMessage: String?
    @Published var outputURL: URL?
    @Published var savedToPhotos = false
    @Published var statusMessage: String?
    @Published var isImporting = false

    // Models are loaded lazily inside the detached run task: loading
    // ~300 MB of CoreML models in init() froze the UI on a white screen.
    var isAlignOnlyMode: Bool {
        Bundle.main.url(forResource: "inswapper_128", withExtension: "mlmodelc") == nil
    }
    var canRun: Bool { sourceImage != nil && videoURL != nil && !isRunning && !isImporting }

    // Crash breadcrumb: if the app is killed mid-run (build 12 closed
    // at 1%), the next launch says exactly where it stopped instead of
    // leaving Eli to guess.
    private static let runInProgressKey = "faceswap.runInProgress"
    private static let lastStageKey = "faceswap.lastStage"
    private static let lastPercentKey = "faceswap.lastPercent"

    init() {
        let defaults = UserDefaults.standard
        if defaults.bool(forKey: Self.runInProgressKey) {
            let stage = defaults.string(forKey: Self.lastStageKey) ?? "starting"
            let percent = defaults.integer(forKey: Self.lastPercentKey)
            statusMessage = "Last run closed at \(percent)% — \(stage) Pick the same photo and video and run again; this build uses far less memory."
            defaults.set(false, forKey: Self.runInProgressKey)
        }
    }

    private func recordStage(_ stage: String) {
        UserDefaults.standard.set(stage, forKey: Self.lastStageKey)
    }

    private func recordPercent(_ percent: Int) {
        UserDefaults.standard.set(percent, forKey: Self.lastPercentKey)
    }

    private func setRunInProgress(_ inProgress: Bool) {
        UserDefaults.standard.set(inProgress, forKey: Self.runInProgressKey)
    }

    /// Immediate Apple Vision check when the source photo is picked, so
    /// face identification is confirmed before Run is ever tapped.
    func checkSourceFace() {
        guard let sourceImage else { return }
        statusMessage = "Checking the source photo for a face…"
        Task {
            let found = await Task.detached(priority: .userInitiated) {
                FacePipeline.quickSourceFaceCheck(image: sourceImage)
            }.value
            guard self.sourceImage === sourceImage else { return }
            self.statusMessage = found
                ? "Face found in the source photo. Pick a target video, then tap Run face swap."
                : "Apple Vision could not confirm a face in that photo. The backup detectors and the all-face fallback will still run when you tap Run face swap."
        }
    }

    func run() {
        guard let sourceImage, let videoURL else { return }
        isRunning = true
        errorMessage = nil
        outputURL = nil
        savedToPhotos = false
        progress = 0
        statusMessage = "Loading models and starting…"
        setRunInProgress(true)
        recordStage("loading models")
        recordPercent(0)
        Task {
            do {
                let url = try await Self.process(source: sourceImage, videoURL: videoURL) { value in
                    self.progress = value
                    self.recordPercent(Int(value * 100))
                } onStatus: { message in
                    self.statusMessage = message
                    self.recordStage(message)
                }
                self.outputURL = url
                self.progress = 1
                self.statusMessage = "Done — preview below."
            } catch {
                self.errorMessage = (error as? LocalizedError)?.errorDescription
                    ?? error.localizedDescription
            }
            self.setRunInProgress(false)
            self.isRunning = false
        }
    }

    /// Spec-shaped entry point: run the pipeline and return the output URL.
    func run(source: UIImage, videoURL: URL) async throws -> URL {
        isRunning = true
        errorMessage = nil
        progress = 0
        defer { isRunning = false }
        let url = try await Self.process(source: source, videoURL: videoURL) { value in
            self.progress = value
        }
        outputURL = url
        progress = 1
        return url
    }

    /// Runs the pipeline off the main actor, throttling progress updates
    /// to whole-percent changes so the UI is not flooded per frame.
    private static func process(source: UIImage, videoURL: URL,
                                onProgress: @escaping @MainActor (Double) -> Void,
                                onStatus: @escaping @MainActor (String) -> Void = { _ in }) async throws -> URL {
        try await Task.detached(priority: .userInitiated) {
            let pipeline = FacePipeline()
            var lastPercent = -1
            return try await pipeline.processVideo(source: source, videoURL: videoURL, progress: { value in
                let percent = Int(value * 100)
                if percent != lastPercent {
                    lastPercent = percent
                    Task { @MainActor in onProgress(value) }
                }
            }, status: { message in
                Task { @MainActor in onStatus(message) }
            })
        }.value
    }

    func saveToPhotos() {
        guard let outputURL else { return }
        Task {
            do {
                let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
                guard status == .authorized || status == .limited else {
                    errorMessage = "Photo library access was denied, so the video could not be saved."
                    return
                }
                try await PHPhotoLibrary.shared().performChanges {
                    PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: outputURL)
                }
                savedToPhotos = true
            } catch {
                errorMessage = "Saving to Photos failed: \(error.localizedDescription)"
            }
        }
    }
}
