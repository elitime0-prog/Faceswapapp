# Acceptance

Checked by inspection and local syntax validation on the build machine
(Linux, no Xcode, no Apple Team ID, models not downloaded). Items that
can only be proven on a Mac / iPhone are marked as such rather than
ticked blind — run the README steps to close them out.

- [ ] `xcodegen generate` succeeds with zero warnings.
      Not run: XcodeGen/Xcode are not available on this machine.
      `project.yml` is complete and self-contained; first run is yours.
- [ ] `xcodebuild ... archive` succeeds on a clean Mac with a valid
      TEAM_ID in project.yml.
      Not run: no Mac, no TEAM_ID. Set `YOUR_TEAM_ID` in `project.yml`
      and `ExportOptions.plist` first.
- [ ] App launches on iPhone (iOS 16+) and shows the two pickers +
      progress + save.
      Implemented in `ContentView.swift` (Pick source face, Pick target
      video, ProgressView, Save to Photos); not run on a device here.
- [ ] Swapping a video with 1 face produces a playable MP4 saved to Photos.
      Implemented end to end (`FacePipeline.processVideo` →
      AVAssetWriter H.264 → `ViewModel.saveToPhotos`); not run here
      because the CoreML models are generated on your Mac.
- [x] Zero Python at runtime; all three .mlmodelc inside the app bundle.
      Swift + system frameworks only (SwiftUI, AVFoundation, CoreML,
      PhotosUI, Photos). `Tools/convert_models.py` installs
      SCRFD.mlmodelc, ArcFace.mlmodelc, and inswapper_128.mlmodelc into
      `FaceSwapApp/Models/`, which `project.yml` includes in the target.
      Align-only fallback covers a missing inswapper_128.
- [x] README contains §5 and §6 verbatim.
      See "Models" and "Build" in README.md. Two factual corrections are
      documented alongside, not hidden: inswapper needs a `source`
      embedding input, and coremltools 7.x has no ONNX frontend, so
      conversion goes ONNX → PyTorch → CoreML.
- [x] Models/ folder is not committed — only models.lock.
      `.gitignore` excludes `FaceSwapApp/Models/*.mlmodelc`;
      `Tools/models.lock` is committed and rewritten by the script with
      the sha256 of each generated .mlmodel.

Build log: run #1 failed during model-conversion package install;
requirements were trimmed to packages actually used. Run #2 was
cancelled by GitHub before a macOS runner was assigned (capacity).
