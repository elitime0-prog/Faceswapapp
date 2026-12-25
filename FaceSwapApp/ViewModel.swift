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

    private let pipeline = FacePipeline()

    var isAlignOnlyMode: Bool { pipeline.isAlignOnlyMode }
    var canRun: Bool { sourceImage != nil && videoURL != nil && !isRunning }

    func run() {
        guard let sourceImage, let videoURL else { return }
        isRunning = true
        errorMessage = nil
        outputURL = nil
        savedToPhotos = false
        progress = 0
        let pipeline = self.pipeline
        Task {
            do {
                let url = try await Task.detached(priority: .userInitiated) {
                    try await pipeline.processVideo(source: sourceImage, videoURL: videoURL) { value in
                        Task { @MainActor in self.progress = value }
                    }
                }.value
                self.outputURL = url
                self.progress = 1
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
        let pipeline = self.pipeline
        let url = try await Task.detached(priority: .userInitiated) {
            try await pipeline.processVideo(source: source, videoURL: videoURL) { value in
                Task { @MainActor in self.progress = value }
            }
        }.value
        outputURL = url
        progress = 1
        return url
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
