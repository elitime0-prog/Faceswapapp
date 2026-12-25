# FaceSwapApp

Native SwiftUI iOS app (iOS 16+, arm64) that ports the Python
OpenCV + insightface face-swap pipeline to 100% on-device CoreML.
No Python at runtime, no backend, no network calls, no third-party
Swift packages. XcodeGen is used only to generate the Xcode project.

Pipeline per frame: decode with AVAssetReader → detect face bbox +
5 keypoints with SCRFD (buffalo_l) → align to 112×112 (ArcFace) /
128×128 (inswapper) with the standard ArcFace similarity transform →
swap with inswapper_128 using the source face's ArcFace embedding →
paste back with a feathered elliptical mask → re-encode with
AVAssetWriter (H.264, same resolution and frame rate as the input).

Edge cases: 0 faces in a frame → frame copied unchanged; more than
1 face → only the largest is swapped; no face in the source image →
red error banner. If `inswapper_128.mlmodelc` is missing from the app
bundle, the app runs in align-only mode (the aligned source face is
pasted onto the target) so it still builds and runs.

## Models

The AI cannot download or convert models. It must:

Write Tools/convert_models.py that downloads buffalo_l.zip (from insightface's official release URL) + inswapper_128.onnx, then converts each ONNX → .mlmodel with coremltools 7.x, float16, and records sha256 in models.lock. User runs this once on a Mac.
Write the Swift code against the same input/output tensor names that script produces:
SCRFD: input input, outputs score, bbox, kps.
ArcFace: input input, output embedding (512-d).
inswapper_128: input target 128×128, output output 128×128.
Include a fallback: if inswapper_128 is missing, run FacePipeline in "align-only" mode (paste the aligned source onto the target — no swap) so the app still builds and runs.

Two implementation notes on that contract, both handled in
`Tools/convert_models.py`:

- inswapper_128 also needs the source identity, so the converted model
  has a second input, `source` [1, 512]: the raw L2-normalized ArcFace
  embedding. The script bakes insightface's emap projection
  (`latent = normalize(embedding @ emap)`) into the converted graph.
- coremltools 7.x no longer ships an ONNX frontend, so the script
  converts ONNX → PyTorch (onnx2torch) → CoreML (coremltools 7.x,
  mlprogram, float16), then compiles each `.mlmodel` to `.mlmodelc`
  with `xcrun coremlc` and copies it into `FaceSwapApp/Models/`.
  SCRFD's nine stride outputs are concatenated in the graph into
  `score` [16800, 1], `bbox` [16800, 4], and `kps` [16800, 10]
  (strides 8/16/32, in that order), which is the layout
  `FacePipeline.detect` decodes.

The `FaceSwapApp/Models/` folder is not committed — only
`Tools/models.lock` is. You generate the models locally with the
script below.

Licensing: insightface buffalo_l and inswapper_128 are released for
non-commercial research use only. Do not ship them in a commercial app.

## Build

```bash
# 1. Install XcodeGen (one-time)
brew install xcodegen
# 2. Convert models (one-time, ~10 min)
python3 -m venv .venv && source .venv/bin/activate
pip install -r Tools/requirements.txt   # coremltools==7.2 onnxruntime==1.17 insightface
python Tools/convert_models.py          # prints sha256s and copies .mlmodelc into FaceSwapApp/Models/
# 3. Generate project
xcodegen generate
# 4. Build + sign (set your TEAM_ID and bundle id in project.yml first)
xcodebuild -project FaceSwapApp.xcodeproj -scheme FaceSwapApp \
  -destination 'generic/platform=iOS' \
  -configuration Release \
  -archivePath build/FaceSwapApp.xcarchive archive
xcodebuild -exportArchive -archivePath build/FaceSwapApp.xcarchive \
  -exportPath build/ipa -exportOptionsPlist ExportOptions.plist
# → build/ipa/FaceSwapApp.ipa
```

### One-command IPA

On a Mac, `./build_ipa.sh` does all of the above (model conversion on
first run, XcodeGen, archive, packaging). With no `TEAM_ID` set it
produces `build/FaceSwapApp-unsigned.ipa`, which AltStore / SideStore /
Sideloadly sign with your Apple ID at install time.
`TEAM_ID=ABCDE12345 ./build_ipa.sh` produces a signed
`build/ipa/FaceSwapApp.ipa` instead.

No Mac? Push this project to GitHub and run the included
`.github/workflows/build-ipa.yml` workflow — it converts the models and
builds the unsigned IPA on a GitHub-hosted Mac runner, then uploads it
as the `FaceSwapApp-unsigned-ipa` artifact.

Before step 4, replace `YOUR_TEAM_ID` in both `project.yml`
(`DEVELOPMENT_TEAM`) and `ExportOptions.plist` (`teamID`) with your
Apple Developer Team ID, and change `PRODUCT_BUNDLE_IDENTIFIER` in
`project.yml` if `com.example.faceswap` is taken. A free personal
team works; the resulting build is signed for 7-day sideloading.

## Layout

```
FaceSwapApp/
├── project.yml                  XcodeGen spec (committed)
├── ExportOptions.plist          development export; set teamID
├── FaceSwapApp/
│   ├── FaceSwapApp.swift
│   ├── ContentView.swift        pickers + progress + save
│   ├── ViewModel.swift          async pipeline, progress
│   ├── FacePipeline.swift       detect → align → swap → blend
│   ├── Models/                  *.mlmodelc generated locally, not committed
│   └── Info.plist               camera + photo library usage keys
├── Tools/
│   ├── convert_models.py        one-time on a Mac
│   ├── requirements.txt
│   └── models.lock              sha256 of each .mlmodel
├── Acceptance.md
└── README.md
```
