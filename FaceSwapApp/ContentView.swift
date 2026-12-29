import AVKit
import CoreTransferable
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// Where an imported video is copied so the pipeline can read it for the
/// whole run. Chrome downloads can be named with just the resolution and
/// no extension (e.g. "1280x720"), which greyed the file out in the
/// picker and would leave AVFoundation unable to tell what container it
/// is, so anything without a known video extension gets ".mp4" appended.
func importedVideoDestination(for originalName: String) -> URL {
    var destination = FileManager.default.temporaryDirectory
        .appendingPathComponent("target-\(UUID().uuidString)-\(originalName)")
    let knownVideoExtensions = ["mp4", "mov", "m4v", "avi", "mpg", "mpeg", "ts", "m2ts", "3gp", "3gpp"]
    if !knownVideoExtensions.contains(destination.pathExtension.lowercased()) {
        destination = destination.appendingPathExtension("mp4")
    }
    return destination
}

/// A video picked from the Photos library, copied into a temporary file
/// the pipeline can read for the whole run.
struct Movie: Transferable {
    let url: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { movie in
            SentTransferredFile(movie.url)
        } importing: { received in
            let destination = importedVideoDestination(for: received.file.lastPathComponent)
            try FileManager.default.copyItem(at: received.file, to: destination)
            return Movie(url: destination)
        }
    }
}

struct ContentView: View {
    @StateObject private var viewModel = ViewModel()
    @State private var sourceItem: PhotosPickerItem?
    @State private var videoItem: PhotosPickerItem?
    @State private var showingVideoPhotosPicker = false
    @State private var showingVideoImporter = false

    var body: some View {
        NavigationStack {
          ScrollView {
            VStack(spacing: 20) {
                Text("Build 15")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .trailing)

                if let errorMessage = viewModel.errorMessage {
                    Text(errorMessage)
                        .font(.subheadline)
                        .foregroundStyle(.white)
                        .padding()
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.red, in: RoundedRectangle(cornerRadius: 10))
                }

                if viewModel.isAlignOnlyMode {
                    Text("Align-only mode: inswapper_128.mlmodelc is not in the app bundle, so the aligned source face will be pasted instead of swapped.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }

                if let sourceImage = viewModel.sourceImage {
                    Image(uiImage: sourceImage)
                        .resizable()
                        .scaledToFit()
                        .frame(maxHeight: 220)
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                }

                PhotosPicker(selection: $sourceItem, matching: .images) {
                    Label("Pick source face", systemImage: "person.crop.square")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.isRunning)

                // Library first: Eli's Chrome video only works picked from
                // the Photos library. Presented via the photosPicker
                // modifier from a plain button so it reliably opens.
                Button {
                    showingVideoPhotosPicker = true
                } label: {
                    Label(viewModel.videoURL == nil ? "Pick video from Photos library" : "Target: \(viewModel.videoURL!.lastPathComponent)",
                          systemImage: "photo.on.rectangle")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.isRunning || viewModel.isImporting)

                Button {
                    showingVideoImporter = true
                } label: {
                    Label("Pick video from Files", systemImage: "folder")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(viewModel.isRunning || viewModel.isImporting)

                if viewModel.isRunning || viewModel.progress > 0 {
                    ProgressView(value: viewModel.progress) {
                        Text(viewModel.isRunning
                             ? "Swapping faces… \(Int(viewModel.progress * 100))%"
                             : "Done")
                    }
                }

                Button {
                    viewModel.run()
                } label: {
                    Label(viewModel.runButtonTitle, systemImage: "wand.and.stars")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(!viewModel.canRun)

                if let outputURL = viewModel.outputURL {
                    VideoPlayer(player: AVPlayer(url: outputURL))
                        .frame(height: 240)
                        .clipShape(RoundedRectangle(cornerRadius: 12))

                    Button {
                        viewModel.saveToPhotos()
                    } label: {
                        Label(viewModel.savedToPhotos ? "Saved to Photos" : "Save to Photos",
                              systemImage: viewModel.savedToPhotos ? "checkmark.circle.fill" : "square.and.arrow.down")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .disabled(viewModel.savedToPhotos)
                }

                if let status = viewModel.statusMessage {
                    Text(status)
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }

                if viewModel.isImporting {
                    ProgressView("Importing video…")
                }
            }
            .padding()
          }
            .navigationTitle("FaceSwap")
            .onChange(of: sourceItem) { item in
                guard let item else { return }
                Task {
                    if let data = try? await item.loadTransferable(type: Data.self),
                       let image = UIImage(data: data) {
                        // Downscale huge photos so display and detection stay fast.
                        let maxSide: CGFloat = 1024
                        let scale = min(1, maxSide / max(image.size.width, image.size.height))
                        if scale < 1,
                           let thumb = await image.preparingThumbnail(
                               of: CGSize(width: image.size.width * scale,
                                          height: image.size.height * scale)) {
                            viewModel.sourceImage = thumb
                        } else {
                            viewModel.sourceImage = image
                        }
                        viewModel.errorMessage = nil
                        viewModel.discardResumableJob()
                        viewModel.checkSourceFace()
                    }
                }
            }
            .onChange(of: videoItem) { item in
                guard let item else { return }
                viewModel.isImporting = true
                viewModel.errorMessage = nil
                viewModel.statusMessage = "Importing video…"
                Task {
                    do {
                        if let movie = try await item.loadTransferable(type: Movie.self) {
                            viewModel.discardResumableJob()
                            viewModel.videoURL = movie.url
                            viewModel.errorMessage = nil
                            viewModel.statusMessage = "Video loaded: \(movie.url.lastPathComponent). Pick a source face, then tap Run face swap."
                        } else {
                            viewModel.errorMessage = "Could not import that video. Try a different clip, or pick it from Files instead."
                            viewModel.statusMessage = nil
                        }
                    } catch {
                        viewModel.errorMessage = "Could not import that video: \(error.localizedDescription)"
                        viewModel.statusMessage = nil
                    }
                    viewModel.isImporting = false
                    // Clear the selection so the same video can be picked again.
                    videoItem = nil
                }
            }
            .photosPicker(isPresented: $showingVideoPhotosPicker,
                          selection: $videoItem,
                          matching: .videos)
            // Allow any file here: Eli's video file was greyed out by the
            // movie-type filter, so tapping it did nothing at all. If the
            // picked file is not a readable video, the import/run errors
            // below say so instead of the picker silently ignoring taps.
            .fileImporter(isPresented: $showingVideoImporter,
                          allowedContentTypes: [.data]) { result in
                switch result {
                case .success(let url):
                    // Copy out of the security-scoped location so the
                    // pipeline can read it for the whole run. Off the main
                    // thread: a synchronous copy of a large video froze
                    // the UI on a white screen.
                    viewModel.isImporting = true
                    viewModel.statusMessage = "Importing video…"
                    Task {
                        let result: Result<URL, Error> = await Task.detached(priority: .userInitiated) {
                            let scoped = url.startAccessingSecurityScopedResource()
                            defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                            let destination = importedVideoDestination(for: url.lastPathComponent)
                            do {
                                try FileManager.default.copyItem(at: url, to: destination)
                                return .success(destination)
                            } catch {
                                return .failure(error)
                            }
                        }.value
                        viewModel.isImporting = false
                        switch result {
                        case .success(let destination):
                            viewModel.discardResumableJob()
                            viewModel.videoURL = destination
                            viewModel.errorMessage = nil
                            viewModel.statusMessage = "Video loaded: \(destination.lastPathComponent). Pick a source face, then tap Run face swap."
                        case .failure(let error):
                            viewModel.errorMessage = "Could not import that video: \(error.localizedDescription)"
                            viewModel.statusMessage = nil
                        }
                    }
                case .failure(let error):
                    viewModel.errorMessage = "Could not import that video: \(error.localizedDescription)"
                }
            }
        }
    }
}
