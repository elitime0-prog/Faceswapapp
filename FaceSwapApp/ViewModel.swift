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

    func run() {
        guard let sourceImage, let videoURL else { return }
        isRunning = true
        errorMessage = nil
        outputURL = nil
        savedToPhotos = false
        progress = 0
        statusMessage = "Loading models and starting…"
        Task {
            do {
                let url = try await Self.process(source: sourceImage, videoURL: videoURL) { value in
                    self.progress = value
                    self.statusMessage = "Swapping faces… \(Int(value * 100))%"
                }
                self.outputURL = url
                self.progress = 1
                self.statusMessage = "Done — preview below."
            } catch {
                self.errorMessage = (error as? LocalizedError)?.errorDescription
                    ?? error.localizedDescription
            }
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
                                onProgress: @escaping @MainActor (Double) -> Void) async throws -> URL {
        try await Task.detached(priority: .userInitiated) {
            let pipeline = FacePipeline()
            var lastPercent = -1
            return try await pipeline.processVideo(source: source, videoURL: videoURL) { value in
                let percent = Int(value * 100)
                if percent != lastPercent {
                    lastPercent = percent
                    Task { @MainActor in onProgress(value) }
                }
            }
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
