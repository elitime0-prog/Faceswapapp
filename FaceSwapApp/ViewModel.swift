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
    @Published var hasResumableJob = false
    var runButtonTitle: String { hasResumableJob ? "Resume face swap" : "Run face swap" }

    // Models are loaded lazily inside the detached run task: loading
    // ~300 MB of CoreML models in init() froze the UI on a white screen.
    var isAlignOnlyMode: Bool {
        Bundle.main.url(forResource: "hyperswap_1b_256", withExtension: "mlmodelc") == nil
            && Bundle.main.url(forResource: "inswapper_128", withExtension: "mlmodelc") == nil
    }
    var canRun: Bool { sourceImage != nil && videoURL != nil && !isRunning && !isImporting }

    // Crash breadcrumb: if the app is killed mid-run (build 12 closed
    // at 1%), the next launch says exactly where it stopped instead of
    // leaving Eli to guess.
    private static let runInProgressKey = "faceswap.runInProgress"
    private static let lastStageKey = "faceswap.lastStage"
    private static let lastPercentKey = "faceswap.lastPercent"

    // Checkpointed job: inputs and finished 3-second segments live in
    // Documents, so leaving the app (or iOS killing it) loses at most
    // the segment in progress, never the whole run.
    struct JobState: Codable, Sendable {
        var nextSegment: Int
        var totalSwappedFrames: Int
    }

    nonisolated static var jobDirectory: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("FaceSwapJob", isDirectory: true)
    }
    nonisolated static var jobStateURL: URL { jobDirectory.appendingPathComponent("job-state.json") }
    nonisolated static var jobSourceURL: URL { jobDirectory.appendingPathComponent("source.jpg") }
    nonisolated static var jobVideoURL: URL { jobDirectory.appendingPathComponent("target.mp4") }

    nonisolated static func loadJobState() -> JobState? {
        guard let data = try? Data(contentsOf: jobStateURL) else { return nil }
        return try? JSONDecoder().decode(JobState.self, from: data)
    }

    nonisolated static func saveJobState(_ state: JobState) {
        try? FileManager.default.createDirectory(at: jobDirectory,
                                                 withIntermediateDirectories: true)
        if let data = try? JSONEncoder().encode(state) {
            try? data.write(to: jobStateURL, options: .atomic)
        }
    }

    nonisolated static func clearJobState() {
        try? FileManager.default.removeItem(at: jobStateURL)
    }

    /// Picking new inputs abandons any checkpointed job.
    func discardResumableJob() {
        guard hasResumableJob else { return }
        hasResumableJob = false
        Self.clearJobState()
    }

    init() {
        let defaults = UserDefaults.standard
        if let state = Self.loadJobState(),
           FileManager.default.fileExists(atPath: Self.jobSourceURL.path),
           FileManager.default.fileExists(atPath: Self.jobVideoURL.path),
           let data = try? Data(contentsOf: Self.jobSourceURL),
           let image = UIImage(data: data) {
            sourceImage = image
            videoURL = Self.jobVideoURL
            hasResumableJob = true
            statusMessage = "Unfinished swap found — \(state.nextSegment) part(s) already done and saved. Tap Resume face swap to continue where it stopped."
            defaults.set(false, forKey: Self.runInProgressKey)
        } else if defaults.bool(forKey: Self.runInProgressKey) {
            let stage = defaults.string(forKey: Self.lastStageKey) ?? "starting"
            let percent = defaults.integer(forKey: Self.lastPercentKey)
            statusMessage = "Last run closed at \(percent)% — \(stage)"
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
        let resume = hasResumableJob
        isRunning = true
        errorMessage = nil
        outputURL = nil
        savedToPhotos = false
        if !resume { progress = 0 }
        statusMessage = resume ? "Resuming from the last checkpoint…" : "Loading models and starting…"
        setRunInProgress(true)
        recordStage(resume ? "resuming" : "loading models")
        // Keep the screen awake and ask iOS for background grace time;
        // checkpoints cover anything longer than the grace period.
        UIApplication.shared.isIdleTimerDisabled = true
        var backgroundTask: UIBackgroundTaskIdentifier = .invalid
        backgroundTask = UIApplication.shared.beginBackgroundTask(withName: "FaceSwap") {
            UIApplication.shared.endBackgroundTask(backgroundTask)
            backgroundTask = .invalid
        }
        Task {
            do {
                let url = try await Self.process(
                    source: sourceImage, videoURL: videoURL, resume: resume,
                    onProgress: { value in
                        self.progress = value
                        self.recordPercent(Int(value * 100))
                    },
                    onStatus: { message in
                        self.statusMessage = message
                        self.recordStage(message)
                    },
                    onSegmentComplete: { nextSegment, totalSwapped in
                        Self.saveJobState(JobState(nextSegment: nextSegment,
                                                   totalSwappedFrames: totalSwapped))
                    })
                self.outputURL = url
                self.progress = 1
                self.statusMessage = "Done — preview below."
                self.hasResumableJob = false
                Self.clearJobState()
            } catch {
                self.errorMessage = (error as? LocalizedError)?.errorDescription
                    ?? error.localizedDescription
                if Self.loadJobState() != nil {
                    self.hasResumableJob = true
                    self.statusMessage = "Progress is saved at the last checkpoint. Tap Resume face swap to continue."
                }
            }
            self.setRunInProgress(false)
            self.isRunning = false
            UIApplication.shared.isIdleTimerDisabled = false
            if backgroundTask != .invalid {
                UIApplication.shared.endBackgroundTask(backgroundTask)
            }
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
                                resume: Bool = false,
                                onProgress: @escaping @MainActor (Double) -> Void,
                                onStatus: @escaping @MainActor (String) -> Void = { _ in },
                                onSegmentComplete: @escaping @MainActor (Int, Int) -> Void = { _, _ in }) async throws -> URL {
        try await Task.detached(priority: .userInitiated) {
            let jobDirectory = Self.jobDirectory
            try? FileManager.default.createDirectory(at: jobDirectory,
                                                     withIntermediateDirectories: true)
            var resumeFromSegment = 0
            var initialSwappedFrames = 0
            var effectiveVideoURL = videoURL
            var effectiveSource = source
            if resume, let state = Self.loadJobState(),
               FileManager.default.fileExists(atPath: Self.jobVideoURL.path) {
                resumeFromSegment = state.nextSegment
                initialSwappedFrames = state.totalSwappedFrames
                effectiveVideoURL = Self.jobVideoURL
                if let data = try? Data(contentsOf: Self.jobSourceURL),
                   let image = UIImage(data: data) {
                    effectiveSource = image
                }
            } else {
                // Fresh job: clear old segments and persist inputs so a
                // killed app can resume without Eli re-picking anything.
                if let contents = try? FileManager.default.contentsOfDirectory(
                    at: jobDirectory, includingPropertiesForKeys: nil) {
                    for file in contents {
                        try? FileManager.default.removeItem(at: file)
                    }
                }
                if let jpeg = source.jpegData(compressionQuality: 0.95) {
                    try? jpeg.write(to: Self.jobSourceURL, options: .atomic)
                }
                try? FileManager.default.copyItem(at: videoURL, to: Self.jobVideoURL)
                if FileManager.default.fileExists(atPath: Self.jobVideoURL.path) {
                    effectiveVideoURL = Self.jobVideoURL
                }
                Self.saveJobState(JobState(nextSegment: 0, totalSwappedFrames: 0))
            }
            let pipeline = FacePipeline()
            var lastPercent = -1
            return try await pipeline.processVideo(
                source: effectiveSource,
                videoURL: effectiveVideoURL,
                jobDirectory: jobDirectory,
                resumeFromSegment: resumeFromSegment,
                initialSwappedFrames: initialSwappedFrames,
                progress: { value in
                    let percent = Int(value * 100)
                    if percent != lastPercent {
                        lastPercent = percent
                        Task { @MainActor in onProgress(value) }
                    }
                },
                status: { message in
                    Task { @MainActor in onStatus(message) }
                },
                segmentComplete: { nextSegment, totalSwapped in
                    Task { @MainActor in onSegmentComplete(nextSegment, totalSwapped) }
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
