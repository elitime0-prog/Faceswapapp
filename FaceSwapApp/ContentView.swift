import AVKit
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var viewModel = ViewModel()
    @State private var sourceItem: PhotosPickerItem?
    @State private var showingVideoImporter = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 20) {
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

                Button {
                    showingVideoImporter = true
                } label: {
                    Label(viewModel.videoURL == nil ? "Pick target video" : "Target: \(viewModel.videoURL!.lastPathComponent)",
                          systemImage: "video")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.isRunning)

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
                    Label("Run face swap", systemImage: "wand.and.stars")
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

                Spacer()
            }
            .padding()
            .navigationTitle("FaceSwap")
            .onChange(of: sourceItem) { item in
                guard let item else { return }
                Task {
                    if let data = try? await item.loadTransferable(type: Data.self),
                       let image = UIImage(data: data) {
                        viewModel.sourceImage = image
                        viewModel.errorMessage = nil
                    }
                }
            }
            .fileImporter(isPresented: $showingVideoImporter,
                          allowedContentTypes: [.movie, .mpeg4Movie, .quickTimeMovie]) { result in
                switch result {
                case .success(let url):
                    // Copy out of the security-scoped location so the
                    // pipeline can read it for the whole run.
                    let scoped = url.startAccessingSecurityScopedResource()
                    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                    let destination = FileManager.default.temporaryDirectory
                        .appendingPathComponent("target-\(UUID().uuidString)-\(url.lastPathComponent)")
                    do {
                        try FileManager.default.copyItem(at: url, to: destination)
                        viewModel.videoURL = destination
                        viewModel.errorMessage = nil
                    } catch {
                        viewModel.errorMessage = "Could not import that video: \(error.localizedDescription)"
                    }
                case .failure(let error):
                    viewModel.errorMessage = "Could not import that video: \(error.localizedDescription)"
                }
            }
        }
    }
}
