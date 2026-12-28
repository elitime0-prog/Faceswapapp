#!/usr/bin/env python3
"""
One-time model conversion, run on a Mac (see README.md).

Downloads insightface buffalo_l (SCRFD det_10g + ArcFace w600k_r50) and
inswapper_128.onnx, rewrites each ONNX graph so its tensor names match what
the Swift code expects, converts to CoreML (mlprogram, float16) with
coremltools 7.x, compiles to .mlmodelc with `xcrun coremlc`, copies the
bundles into FaceSwapApp/Models/, and records sha256 hashes in
Tools/models.lock.

Tensor contract with FacePipeline.swift:
  SCRFD:          input  "input"  [1, 3, 640, 640]
                  outputs "score" [16800, 1], "bbox" [16800, 4], "kps" [16800, 10]
                  (strides 8/16/32 concatenated in that order)
  ArcFace:        input  "input"  [1, 3, 112, 112]
                  output "embedding" [1, 512]
  inswapper_128:  inputs "target" [1, 3, 128, 128], "source" [1, 512]
                  output "output" [1, 3, 128, 128]
                  The "source" input is the raw L2-normalized ArcFace
                  embedding: the inswapper emap projection
                  (latent = normalize(embedding @ emap)) is baked into the
                  converted graph, exactly as insightface does at runtime.

Note: coremltools 7.x no longer ships an ONNX frontend, so conversion goes
ONNX -> PyTorch (onnx2torch) -> CoreML (coremltools). If a future
coremltools restores direct ONNX conversion this script still works via
the PyTorch path.

Model licensing: insightface buffalo_l and inswapper_128 are released for
non-commercial research use only. Do not ship them in a commercial app.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import onnx
import requests
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "Tools"
DOWNLOADS = TOOLS / "downloads"
BUILD = TOOLS / "build"
MODELS_DIR = ROOT / "FaceSwapApp" / "Models"
LOCK_FILE = TOOLS / "models.lock"

BUFFALO_L_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
# insightface distributes inswapper_128.onnx via its model zoo; mirrors move,
# so try the known locations in order. Override with INSWAPPER_URL if needed.
INSWAPPER_URLS = [
    os.environ.get("INSWAPPER_URL", ""),
    "https://github.com/deepinsight/insightface/releases/download/v0.7/inswapper_128.onnx",
    "https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx",
]


def download(url: str, destination: Path) -> Path:
    if destination.exists() and destination.stat().st_size > 0:
        print(f"  already downloaded: {destination.name}")
        return destination
    print(f"  downloading {url}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in response.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    tmp.rename(destination)
    return destination


def download_inswapper() -> Path:
    destination = DOWNLOADS / "inswapper_128.onnx"
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    errors = []
    for url in [u for u in INSWAPPER_URLS if u]:
        try:
            return download(url, destination)
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            errors.append(f"{url}: {exc}")
    raise SystemExit(
        "Could not download inswapper_128.onnx from any known mirror:\n  "
        + "\n  ".join(errors)
        + "\nDownload it manually from the insightface model zoo, place it at "
        + str(destination)
        + ", and re-run. (Or set INSWAPPER_URL.)"
    )


def set_input_shape(model: onnx.ModelProto, name: str, shape: list[int]) -> None:
    for value_info in list(model.graph.input) + list(model.graph.value_info):
        if value_info.name == name:
            dims = value_info.type.tensor_type.shape.dim
            del dims[:]
            for size in shape:
                dims.append(helper.make_tensor_type_proto(TensorProto.FLOAT, [size]).tensor_type.shape.dim[0])
            return


def rename_tensor(model: onnx.ModelProto, old: str, new: str) -> None:
    if old == new:
        return
    for node in model.graph.node:
        for i, name in enumerate(node.input):
            if name == old:
                node.input[i] = new
        for i, name in enumerate(node.output):
            if name == old:
                node.output[i] = new
    for collection in (model.graph.input, model.graph.output, model.graph.value_info):
        for value_info in collection:
            if value_info.name == old:
                value_info.name = new
    for initializer in model.graph.initializer:
        if initializer.name == old:
            initializer.name = new


def prepare_scrfd(source: Path) -> Path:
    """det_10g.onnx -> single input, score/bbox/kps concatenated over strides."""
    model = onnx.load(str(source))
    graph = model.graph
    outputs = [o.name for o in graph.output]
    if len(outputs) != 9:
        raise SystemExit(f"det_10g.onnx: expected 9 outputs, got {len(outputs)}: {outputs}")
    # insightface order: scores (strides 8/16/32), bboxes, keypoints.
    groups = {"score": outputs[0:3], "bbox": outputs[3:6], "kps": outputs[6:9]}
    shapes = {"score": [16800, 1], "bbox": [16800, 4], "kps": [16800, 10]}
    del graph.output[:]
    for name, parts in groups.items():
        graph.node.append(helper.make_node("Concat", inputs=parts, outputs=[name], axis=0))
        graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shapes[name]))
    rename_tensor(model, graph.input[0].name, "input")
    set_input_shape(model, "input", [1, 3, 640, 640])
    out = BUILD / "SCRFD.onnx"
    onnx.save(model, str(out))
    return out


def prepare_arcface(source: Path) -> Path:
    model = onnx.load(str(source))
    rename_tensor(model, model.graph.input[0].name, "input")
    rename_tensor(model, model.graph.output[0].name, "embedding")
    set_input_shape(model, "input", [1, 3, 112, 112])
    out = BUILD / "ArcFace.onnx"
    onnx.save(model, str(out))
    return out


def prepare_inswapper(source: Path) -> Path:
    model = onnx.load(str(source))
    graph = model.graph
    input_names = [i.name for i in graph.input
                   if i.name not in {init.name for init in graph.initializer}]
    if len(input_names) != 2:
        raise SystemExit(f"inswapper_128.onnx: expected 2 inputs, got {input_names}")
    # Original order is (target, source).
    rename_tensor(model, input_names[0], "target")
    # Existing nodes consume "source" as the projected latent. Rename those
    # references to "latent", keep the graph input named "source" (the raw
    # ArcFace embedding), and insert latent = normalize(source @ emap).
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == "source":
                node.input[i] = "latent"
    emap = next((init for init in graph.initializer
                 if list(init.dims) == [512, 512]), None)
    if emap is None:
        raise SystemExit("inswapper_128.onnx: could not find the 512x512 emap initializer")
    projection = [
        helper.make_node("MatMul", inputs=["source", emap.name], outputs=["latent_raw"]),
        helper.make_node("ReduceL2", inputs=["latent_raw"], outputs=["latent_norm"],
                         axes=[1], keepdims=1),
        helper.make_node("Div", inputs=["latent_raw", "latent_norm"], outputs=["latent"]),
    ]
    for node in reversed(projection):
        graph.node.insert(0, node)
    rename_tensor(model, graph.output[0].name, "output")
    set_input_shape(model, "target", [1, 3, 128, 128])
    set_input_shape(model, "source", [1, 512])
    out = BUILD / "inswapper_128.onnx"
    onnx.save(model, str(out))
    return out


def convert_to_coreml(onnx_path: Path, name: str,
                      inputs: list[tuple[str, tuple[int, ...]]],
                      outputs: list[str],
                      precision: str = "float16") -> Path:
    """ONNX -> PyTorch (onnx2torch) -> CoreML mlprogram, float16."""
    import coremltools as ct
    import torch
    from onnx2torch import convert as onnx_to_torch

    print(f"  converting {name}: ONNX -> PyTorch")
    torch_model = onnx_to_torch(str(onnx_path))
    torch_model.eval()
    dummy = tuple(torch.randn(*shape) for _, shape in inputs)
    with torch.no_grad():
        traced = torch.jit.trace(torch_model, dummy)
        traced_outputs = traced(*dummy)
    if isinstance(traced_outputs, torch.Tensor):
        traced_outputs = (traced_outputs,)
    if len(traced_outputs) != len(outputs):
        raise SystemExit(f"{name}: expected {len(outputs)} outputs, traced model "
                         f"produced {len(traced_outputs)}")

    print(f"  converting {name}: PyTorch -> CoreML ({precision})")
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name=input_name, shape=shape) for input_name, shape in inputs],
        outputs=[ct.TensorType(name=output_name) for output_name in outputs],
        convert_to="mlprogram",
        compute_precision=(ct.precision.FLOAT32 if precision == "float32"
                           else ct.precision.FLOAT16),
        minimum_deployment_target=ct.target.iOS16,
    )
    # mlprogram models must be saved as .mlpackage bundles, not .mlmodel.
    mlmodel_path = BUILD / f"{name}.mlpackage"
    mlmodel.save(str(mlmodel_path))
    return mlmodel_path


TEST_IMAGE_URLS = {
    "test-group.jpg": "https://raw.githubusercontent.com/deepinsight/insightface/master/python-package/insightface/data/images/t1.jpg",
    "test-all-face.png": "https://raw.githubusercontent.com/deepinsight/insightface/master/python-package/insightface/data/images/Tom_Hanks_54745.png",
}


def _letterboxed(image, shrink: float = 1.0):
    """Mirror FacePipeline.swift: optional shrink into padding, then
    letterbox to 640x640, RGB, (x - 127.5) / 128."""
    import numpy as np
    from PIL import Image

    if shrink != 1.0:
        canvas = Image.new("RGB", image.size, (0, 0, 0))
        small = image.resize((int(image.width * shrink), int(image.height * shrink)))
        canvas.paste(small, ((image.width - small.width) // 2,
                             (image.height - small.height) // 2))
        image = canvas
    scale = min(640 / image.width, 640 / image.height)
    resized = image.resize((round(image.width * scale), round(image.height * scale)))
    canvas = Image.new("RGB", (640, 640), (0, 0, 0))
    canvas.paste(resized, ((640 - resized.width) // 2, (640 - resized.height) // 2))
    array = (np.asarray(canvas).astype(np.float32) - 127.5) / 128.0
    return np.transpose(array, (2, 0, 1))[None]


def validate_coreml(mlmodel_path: Path, name: str) -> None:
    """Run the converted CoreML model on the CI Mac before it ships.

    A model that converts but predicts garbage is exactly the failure
    Eli kept hitting on-device; catching it here means the build fails
    in CI instead of on his phone. macOS only (coremltools prediction).
    """
    if sys.platform != "darwin":
        print(f"  skipping CoreML validation for {name} (not macOS)")
        return
    import coremltools as ct
    import numpy as np

    print(f"  validating {name} CoreML predictions")
    model = ct.models.MLModel(str(mlmodel_path))
    if name == "SCRFD":
        from PIL import Image

        for filename, url in TEST_IMAGE_URLS.items():
            download(url, DOWNLOADS / filename)
        group = Image.open(DOWNLOADS / "test-group.jpg").convert("RGB")
        out = model.predict({"input": _letterboxed(group)})
        best = float(np.asarray(out["score"]).max())
        print(f"    SCRFD group photo best score {best:.3f}")
        if best < 0.5:
            raise SystemExit(f"SCRFD validation failed: group photo best score {best:.3f} < 0.5")
        all_face = Image.open(DOWNLOADS / "test-all-face.png").convert("RGB")
        out = model.predict({"input": _letterboxed(all_face, shrink=0.55)})
        best = float(np.asarray(out["score"]).max())
        print(f"    SCRFD all-face padded best score {best:.3f}")
        if best < 0.5:
            raise SystemExit(f"SCRFD validation failed: all-face padded best score {best:.3f} < 0.5")
    elif name == "ArcFace":
        out = model.predict({"input": np.zeros((1, 3, 112, 112), dtype=np.float32)})
        embedding = np.asarray(out["embedding"]).flatten()
        norm = float(np.linalg.norm(embedding))
        print(f"    ArcFace embedding dim {embedding.size} norm {norm:.3f}")
        if embedding.size != 512 or not np.isfinite(embedding).all() or norm == 0:
            raise SystemExit("ArcFace validation failed: bad embedding")
    elif name == "inswapper_128":
        source = np.zeros((1, 512), dtype=np.float32)
        source[0, 0] = 1.0
        out = model.predict({
            "target": np.zeros((1, 3, 128, 128), dtype=np.float32),
            "source": source,
        })
        output = np.asarray(out["output"])
        print(f"    inswapper output shape {output.shape} "
              f"min {output.min():.3f} max {output.max():.3f}")
        if output.shape != (1, 3, 128, 128) or not np.isfinite(output).all():
            raise SystemExit("inswapper_128 validation failed: bad output")


def compile_and_install(mlmodel_path: Path, name: str) -> Path:
    """Compile .mlmodel -> .mlmodelc and copy into FaceSwapApp/Models/."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    destination = MODELS_DIR / f"{name}.mlmodelc"
    if destination.exists():
        shutil.rmtree(destination)
    result = subprocess.run(
        ["xcrun", "coremlc", "compile", str(mlmodel_path), str(BUILD)],
        capture_output=True, text=True)
    compiled = BUILD / f"{name}.mlmodelc"
    if result.returncode != 0 or not compiled.exists():
        raise SystemExit(
            f"xcrun coremlc compile failed for {name} (this step needs a Mac "
            f"with Xcode):\n{result.stdout}\n{result.stderr}")
    shutil.copytree(compiled, destination)
    return destination


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_dir():
        for file in sorted(p for p in path.rglob("*") if p.is_file()):
            digest.update(str(file.relative_to(path)).encode())
            digest.update(file.read_bytes())
    else:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> int:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)

    print("Downloading models…")
    buffalo_zip = download(BUFFALO_L_URL, DOWNLOADS / "buffalo_l.zip")
    inswapper_onnx = download_inswapper()

    buffalo_dir = DOWNLOADS / "buffalo_l"
    if not buffalo_dir.exists():
        with zipfile.ZipFile(buffalo_zip) as archive:
            archive.extractall(buffalo_dir)
    det = next(buffalo_dir.rglob("det_10g.onnx"), None)
    rec = next(buffalo_dir.rglob("w600k_r50.onnx"), None)
    if det is None or rec is None:
        raise SystemExit(f"buffalo_l.zip did not contain det_10g.onnx / w600k_r50.onnx "
                         f"(looked in {buffalo_dir})")

    # SCRFD in float32: it is small (17 MB) and detection precision is
    # the thing that kept failing; the big models stay float16.
    jobs = [
        ("SCRFD", prepare_scrfd(det),
         [("input", (1, 3, 640, 640))], ["score", "bbox", "kps"], "float32"),
        ("ArcFace", prepare_arcface(rec),
         [("input", (1, 3, 112, 112))], ["embedding"], "float16"),
        ("inswapper_128", prepare_inswapper(inswapper_onnx),
         [("target", (1, 3, 128, 128)), ("source", (1, 512))], ["output"], "float16"),
    ]

    lock_lines = []
    for name, prepared_onnx, inputs, outputs, precision in jobs:
        mlmodel_path = convert_to_coreml(prepared_onnx, name, inputs, outputs, precision)
        validate_coreml(mlmodel_path, name)
        installed = compile_and_install(mlmodel_path, name)
        digest = sha256_of(mlmodel_path)
        lock_lines.append(f"{name}.mlpackage  sha256:{digest}")
        print(f"  {name}: {installed}  sha256:{digest}")

    LOCK_FILE.write_text("\n".join(lock_lines) + "\n")
    print(f"Wrote {LOCK_FILE}")
    print("Done. Now run: xcodegen generate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
