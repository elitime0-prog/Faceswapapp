#!/usr/bin/env python3
"""
One-time model conversion, run on a Mac (see README.md).

Downloads insightface buffalo_l (SCRFD det_10g + ArcFace w600k_r50),
HyperSwap 1b_256, XSeg 3, GPEN-BFR-256 and HRFFA 68-point
landmarker (inswapper_128 dropped
in build 19 after HyperSwap quality was confirmed on device), rewrites
each ONNX graph so its tensor names match what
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
  hyperswap_1b_256: inputs "source" [1, 512] (L2-normalized ArcFace
                  embedding, direct, no emap), "target" [1, 3, 256, 256]
                  RGB normalized to [-1, 1]; outputs "output"
                  [1, 3, 256, 256] in [-1, 1] and "mask" [1, 1, 256, 256].
                  Native 256 swapper (build 17 primary engine).
  xseg_3:         input "input" [1, 256, 256, 3] NHWC BGR in [0, 1],
                  output "output" [1, 256, 256, 1] soft occlusion mask,
                  computed on the ORIGINAL aligned crop so hands/food in
                  front of the face veto the swap there.
  gpen_bfr_256:   input "input" [1, 3, 256, 256] RGB in [-1, 1],
                  output "output" [1, 3, 256, 256] in [-1, 1].
                  Face enhancer, blended 55-70% in Swift (motion-adaptive).
  hrffa:          input "input" [1, 3, 256, 256] BGR in [-1, 1],
                  output "landmarks" [1, 68, 2] normalized [0, 1].
                  68-point landmarker (build 20) run on a bbox-centered
                  crop (scale = 256 / (max(bbox_w, bbox_h) * 1.7), no
                  rotation); derived 5 points drive the warp so the
                  swapped face locks onto a moving head. The graph's
                  second output ("logits") is dropped in prepare.

Note: coremltools 7.x no longer ships an ONNX frontend, so conversion goes
ONNX -> PyTorch (onnx2torch) -> CoreML (coremltools). If a future
coremltools restores direct ONNX conversion this script still works via
the PyTorch path.

Model licensing (personal, non-commercial use only): insightface
buffalo_l and inswapper_128 are non-commercial research; HyperSwap is
ResearchRAIL; XSeg is GPL-3.0; GPEN is non-commercial; HRFFA is MIT. Do not ship them
in a commercial app. Implemented from the models' I/O contracts; no
FaceFusion code is copied (OpenRAIL-AS).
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

# Build 17 models (FaceFusion model asset mirrors).
EXTRA_MODELS = {
    "hyperswap_1b_256.onnx": [
        "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1b_256.onnx",
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1b_256.onnx",
    ],
    "xseg_3.onnx": [
        "https://huggingface.co/facefusion/models-3.2.0/resolve/main/xseg_3.onnx",
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.2.0/xseg_3.onnx",
    ],
    "gpen_bfr_256.onnx": [
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_256.onnx",
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gpen_bfr_256.onnx",
    ],
    "hrffa.onnx": [
        "https://huggingface.co/facefusion/models-3.9.0/resolve/main/hrffa.onnx",
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.9.0/hrffa.onnx",
    ],
}


def download_first(urls: list[str], destination: Path) -> Path:
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    errors = []
    for url in urls:
        try:
            return download(url, destination)
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            errors.append(f"{url}: {exc}")
    raise SystemExit(f"Could not download {destination.name}:\n  " + "\n  ".join(errors))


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


def cast_fp16_to_fp32(model: onnx.ModelProto) -> int:
    """HyperSwap ships fp16 weights and casts inputs to fp16; CPU
    bilinear Resize has no Half kernel in the torch path, so lift the
    graph to fp32. CoreML conversion still emits fp16."""
    import numpy as np
    from onnx import numpy_helper

    count = 0
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            array = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(array, name=init.name))
            count += 1
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT16:
                    array = numpy_helper.to_array(attr.t).astype(np.float32)
                    attr.t.CopyFrom(numpy_helper.from_array(array))
                    count += 1
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT
                    count += 1
    return count


def fold_constants(model: onnx.ModelProto) -> int:
    """Constant-fold subgraphs whose inputs are all known (GPEN's
    StyleGAN weight reshapes etc.) so onnx2torch sees plain
    initializers where it requires them."""
    import numpy as np
    from onnx import numpy_helper

    graph = model.graph
    values = {}
    for init in graph.initializer:
        try:
            values[init.name] = numpy_helper.to_array(init)
        except Exception:  # noqa: BLE001
            pass
    folded: set[int] = set()

    def attrs(node):
        return {a.name: helper.get_attribute_value(a) for a in node.attribute}

    changed = True
    while changed:
        changed = False
        for node in graph.node:
            if id(node) in folded or not node.output:
                continue
            if all(o in values for o in node.output):
                continue
            if node.op_type == "Constant":
                attr = attrs(node)
                if "value" in attr:
                    values[node.output[0]] = numpy_helper.to_array(attr["value"])
                    folded.add(id(node))
                    changed = True
                continue
            if not all((i == "" or i in values) for i in node.input):
                continue
            ins = [values[i] if i else None for i in node.input]
            attr = attrs(node)
            out = None
            try:
                if node.op_type == "Reshape":
                    out = np.reshape(ins[0], tuple(int(x) for x in ins[1]))
                elif node.op_type == "Slice":
                    starts, ends = ins[1], ins[2]
                    axes = ins[3] if len(ins) > 3 and ins[3] is not None else np.arange(len(starts))
                    steps = ins[4] if len(ins) > 4 and ins[4] is not None else np.ones_like(starts)
                    slices = [slice(None)] * ins[0].ndim
                    for start, end, axis, step in zip(starts, ends, axes, steps):
                        slices[int(axis)] = slice(int(start), int(end), int(step))
                    out = ins[0][tuple(slices)]
                elif node.op_type == "Transpose":
                    out = np.transpose(ins[0], attr.get("perm"))
                elif node.op_type == "Unsqueeze":
                    axes = ins[1] if len(ins) > 1 and ins[1] is not None else attr["axes"]
                    out = np.expand_dims(ins[0], tuple(int(x) for x in np.atleast_1d(axes)))
                elif node.op_type == "Squeeze":
                    axes = ins[1] if len(ins) > 1 and ins[1] is not None else attr.get("axes")
                    out = np.squeeze(ins[0], tuple(int(x) for x in np.atleast_1d(axes))
                                     if axes is not None else None)
                elif node.op_type == "Concat":
                    out = np.concatenate(ins, axis=attr["axis"])
                elif node.op_type == "Gather":
                    out = np.take(ins[0], ins[1], axis=attr.get("axis", 0))
                elif node.op_type == "Cast":
                    dtype = {1: np.float32, 6: np.int32, 7: np.int64,
                             10: np.float16, 11: np.float64}.get(attr["to"])
                    if dtype:
                        out = ins[0].astype(dtype)
                elif node.op_type == "Identity":
                    out = ins[0]
                elif node.op_type == "Shape":
                    out = np.array(ins[0].shape, dtype=np.int64)
                elif node.op_type in ("Add", "Sub", "Mul", "Div"):
                    out = {"Add": np.add, "Sub": np.subtract,
                           "Mul": np.multiply, "Div": np.divide}[node.op_type](ins[0], ins[1])
                elif node.op_type == "Tile":
                    out = np.tile(ins[0], tuple(int(x) for x in ins[1]))
                elif node.op_type == "Expand":
                    out = np.broadcast_to(ins[0], tuple(int(x) for x in ins[1])).copy()
            except Exception:  # noqa: BLE001 - leave unfolded
                out = None
            if out is not None:
                values[node.output[0]] = np.asarray(out)
                folded.add(id(node))
                changed = True
    remaining = [n for n in graph.node if id(n) not in folded]
    used = {i for n in remaining for i in n.input if i}
    existing = {i.name for i in graph.initializer}
    for name in used:
        if name in values and name not in existing:
            array = np.ascontiguousarray(values[name])
            tensor = numpy_helper.from_array(array, name=name)
            graph.initializer.append(tensor)
            graph.input.append(helper.make_tensor_value_info(
                name, tensor.data_type, list(array.shape)))
    del graph.node[:]
    graph.node.extend(remaining)
    del graph.value_info[:]
    return len(folded)


def fix_rank6_upsample(model: onnx.ModelProto) -> int:
    """GPEN (TF export) zero-insert upsamples via Reshape to rank 6
    [1,H,1,W,1,C] -> Pad -> Reshape back; CoreML rejects rank > 5.
    Replace each triple with Transpose + nearest Resize + pattern Mul
    + Transpose (Identity when the pad is all zeros)."""
    import numpy as np
    from onnx import numpy_helper

    graph = model.graph
    inits = {i.name: i for i in graph.initializer}

    def init_array(name):
        return numpy_helper.to_array(inits[name]) if name in inits else None

    consumers: dict[str, list] = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    remove: set[int] = set()
    replacements: dict[int, list] = {}
    counter = 0
    for node in list(graph.node):
        if node.op_type != "Reshape" or len(node.input) < 2:
            continue
        shape = init_array(node.input[1])
        if shape is None or len(shape) != 6 or shape[2] != 1 or shape[4] != 1:
            continue
        pad_list = consumers.get(node.output[0], [])
        if len(pad_list) != 1 or pad_list[0].op_type != "Pad":
            continue
        pad = pad_list[0]
        pads = init_array(pad.input[1])
        if pads is None or len(pads) != 12:
            continue
        reshape2_list = consumers.get(pad.output[0], [])
        if len(reshape2_list) != 1 or reshape2_list[0].op_type != "Reshape":
            continue
        reshape2 = reshape2_list[0]
        shape2 = init_array(reshape2.input[1])
        if shape2 is None or len(shape2) != 4:
            continue
        height, width = int(shape[1]), int(shape[3])
        a, b = int(pads[2]), int(pads[8])
        c, d = int(pads[4]), int(pads[10])
        if any(int(pads[i]) != 0 for i in range(12) if i not in (2, 4, 8, 10)):
            continue
        ph, pw = 1 + a + b, 1 + c + d
        if int(shape2[1]) != height * ph or int(shape2[2]) != width * pw:
            continue
        counter += 1
        src, dst = node.input[0], reshape2.output[0]
        if ph == 1 and pw == 1:
            nodes = [helper.make_node("Identity", inputs=[src], outputs=[dst],
                                      name=f"rank6_fix_{counter}")]
        else:
            prefix = f"rank6_fix_{counter}"
            pattern = np.zeros((1, 1, ph, pw), dtype=np.float32)
            pattern[0, 0, a, c] = 1
            graph.initializer.append(numpy_helper.from_array(
                np.array([1, 1, ph, pw], dtype=np.float32), name=prefix + "_scales"))
            graph.initializer.append(numpy_helper.from_array(
                np.array([], dtype=np.float32), name=prefix + "_roi"))
            graph.initializer.append(numpy_helper.from_array(pattern, name=prefix + "_pattern"))
            graph.initializer.append(numpy_helper.from_array(
                np.array([1, 1, height, width], dtype=np.int64), name=prefix + "_tile"))
            nodes = [
                helper.make_node("Transpose", inputs=[src], outputs=[prefix + "_nchw"],
                                 name=prefix + "_t1", perm=[0, 3, 1, 2]),
                helper.make_node("Resize", inputs=[prefix + "_nchw", prefix + "_roi",
                                                   prefix + "_scales"],
                                 outputs=[prefix + "_up"], name=prefix + "_resize", mode="nearest"),
                helper.make_node("Tile", inputs=[prefix + "_pattern", prefix + "_tile"],
                                 outputs=[prefix + "_mask"], name=prefix + "_tile_node"),
                helper.make_node("Mul", inputs=[prefix + "_up", prefix + "_mask"],
                                 outputs=[prefix + "_masked"], name=prefix + "_mul"),
                helper.make_node("Transpose", inputs=[prefix + "_masked"], outputs=[dst],
                                 name=prefix + "_t2", perm=[0, 2, 3, 1]),
            ]
        replacements[id(node)] = nodes
        remove.add(id(pad))
        remove.add(id(reshape2))
    new_nodes = []
    for node in graph.node:
        if id(node) in replacements:
            new_nodes.extend(replacements[id(node)])
        elif id(node) in remove:
            continue
        else:
            new_nodes.append(node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    del graph.value_info[:]
    return counter


def prepare_hyperswap(source: Path) -> Path:
    model = onnx.load(str(source))
    cast = cast_fp16_to_fp32(model)
    print(f"  hyperswap: lifted {cast} fp16 tensors/casts to fp32 for conversion")
    set_input_shape(model, "source", [1, 512])
    set_input_shape(model, "target", [1, 3, 256, 256])
    out = BUILD / "hyperswap_1b_256.onnx"
    onnx.save(model, str(out))
    return out


def prepare_xseg(source: Path) -> Path:
    """XSeg ConvTranspose pads [0,0,1,1] (asymmetric) are not
    implemented in onnx2torch; zero pads + Slice off the extra
    row/column is exactly equivalent."""
    model = onnx.load(str(source))
    graph = model.graph
    for name, vals in [("xseg_slice_starts", [0, 0]),
                       ("xseg_slice_ends", [-1, -1]),
                       ("xseg_slice_axes", [2, 3])]:
        graph.initializer.append(helper.make_tensor(name, TensorProto.INT64, [2], vals))
    new_nodes = []
    for node in graph.node:
        if node.op_type == "ConvTranspose":
            pads = None
            for attr in node.attribute:
                if attr.name == "pads":
                    pads = list(attr.ints)
            if pads == [0, 0, 1, 1]:
                for attr in node.attribute:
                    if attr.name == "pads":
                        del attr.ints[:]
                        attr.ints.extend([0, 0, 0, 0])
                original = node.output[0]
                node.output[0] = original + "_preslice"
                new_nodes.append(node)
                new_nodes.append(helper.make_node(
                    "Slice",
                    inputs=[original + "_preslice", "xseg_slice_starts",
                            "xseg_slice_ends", "xseg_slice_axes"],
                    outputs=[original], name=original + "_slice"))
                continue
        new_nodes.append(node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    for value_info in list(graph.input) + list(graph.output):
        dims = value_info.type.tensor_type.shape.dim
        if dims:
            dims[0].ClearField("dim_param")
            dims[0].dim_value = 1
    out = BUILD / "xseg_3.onnx"
    onnx.save(model, str(out))
    return out


def prepare_gpen(source: Path) -> Path:
    model = onnx.load(str(source))
    folded = fold_constants(model)
    fixed = fix_rank6_upsample(model)
    print(f"  gpen: folded {folded} constant nodes, replaced {fixed} rank-6 upsamples")
    set_input_shape(model, "input", [1, 3, 256, 256])
    out = BUILD / "gpen_bfr_256.onnx"
    onnx.save(model, str(out))
    return out


def prepare_hrffa(source: Path) -> Path:
    """HRFFA (build 20): drop the unused "logits" output and clamp
    Slice ends of INT64_MAX to the shape-inferred dimension.
    coremltools' slice_by_index does np.arange(end) and OOMs on the
    unclamped graph; clamping is exactly equivalent (verified locally:
    prepared-vs-original landmark diff 0.0). Steps initializers are
    shared with starts and left untouched."""
    import numpy as np
    from onnx import numpy_helper

    model = onnx.load(str(source))
    graph = model.graph
    outputs = [o for o in graph.output if o.name == "landmarks"]
    if len(outputs) != 1:
        raise SystemExit(
            f"hrffa: expected a 'landmarks' output, got "
            f"{[o.name for o in graph.output]}")
    del graph.output[:]
    graph.output.extend(outputs)
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {}
    for value_info in list(inferred.graph.value_info) + list(inferred.graph.input):
        dims = [d.dim_value for d in value_info.type.tensor_type.shape.dim]
        if dims and all(d > 0 for d in dims):
            shapes[value_info.name] = dims
    inits = {i.name: i for i in graph.initializer}
    clamped = 0
    for node in graph.node:
        if node.op_type != "Slice" or len(node.input) < 3:
            continue
        ends_init = inits.get(node.input[2])
        if ends_init is None:
            continue
        ends = numpy_helper.to_array(ends_init).astype(np.int64)
        if not (np.abs(ends) > 100000).any():
            continue
        axes = (numpy_helper.to_array(inits[node.input[3]])
                if len(node.input) > 3 and node.input[3] in inits
                else np.arange(len(ends)))
        src_shape = shapes.get(node.input[0])
        new_ends = ends.copy()
        for j, ax in enumerate(axes):
            dim = src_shape[ax] if src_shape and ax < len(src_shape) else 8192
            if abs(new_ends[j]) > 100000:
                new_ends[j] = dim if new_ends[j] > 0 else -dim
        new_name = node.input[2] + "_clamped"
        graph.initializer.append(numpy_helper.from_array(new_ends, name=new_name))
        node.input[2] = new_name
        clamped += 1
    print(f"  hrffa: dropped logits output, clamped {clamped} slice ends")
    set_input_shape(model, "input", [1, 3, 256, 256])
    out = BUILD / "hrffa.onnx"
    onnx.save(model, str(out))
    return out


def install_onnx2torch_patches() -> None:
    """onnx2torch 1.5.13 gaps hit by the build 17 graphs, patched in
    place (pinned version in requirements.txt):
    - Conv/ConvTranspose with dynamic (modulated) weights: GPEN.
      CoreML conv_transpose also requires const weights, so dynamic
      transposed convs decompose to zero-insert + flipped conv2d.
    - Pad with tensor constant value; ReduceSum keepdim int;
      Min/Max via broadcast_to (no CoreML frontend support);
      ConstantOfShape via torch.full (same)."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    from onnx2torch.node_converters import registry
    from onnx2torch.utils.common import OnnxMapping, OperationConverterResult
    from onnx2torch.utils.padding import onnx_auto_pad_to_torch_padding

    class DynamicConv2d(nn.Module):
        def __init__(self, transpose, stride, padding, dilation, groups, output_padding):
            super().__init__()
            self.transpose = transpose
            self.stride = tuple(stride)
            self.padding = tuple(padding)
            self.dilation = tuple(dilation)
            self.groups = groups
            self.output_padding = tuple(output_padding)

        def forward(self, x, weight, bias=None):
            if self.transpose:
                sh, sw = self.stride
                _, _, h, w = x.shape
                up = F.interpolate(x, scale_factor=(sh, sw), mode="nearest")
                pattern = F.pad(torch.ones(1, 1, 1, 1, dtype=x.dtype), (0, sw - 1, 0, sh - 1))
                up = up * pattern.repeat(1, 1, h, w)
                up = up[:, :, :((h - 1) * sh + 1), :((w - 1) * sw + 1)]
                kh, kw = weight.shape[2], weight.shape[3]
                pad_h = (kh - 1) * self.dilation[0] - self.padding[0]
                pad_w = (kw - 1) * self.dilation[1] - self.padding[1]
                up = F.pad(up, (pad_w, pad_w, pad_h, pad_h))
                conv_weight = weight.permute(1, 0, 2, 3).flip(2, 3)
                out = F.conv2d(up, conv_weight, bias, 1, 0, self.dilation, self.groups)
                if self.output_padding != (0, 0):
                    out = F.pad(out, (0, self.output_padding[1], 0, self.output_padding[0]))
                return out
            return F.conv2d(x, weight, bias, self.stride, self.padding,
                            self.dilation, self.groups)

    for op in ("Conv", "ConvTranspose"):
        for version in (1, 11):
            desc = registry.OperationDescription(domain="", operation_type=op, version=version)
            original = registry._CONVERTER_REGISTRY.get(desc)
            if original is None:
                continue

            def make_conv(original=original, op=op):
                def converter(node, graph):
                    weight_name = node.input_values[1]
                    bias_name = node.input_values[2] if len(node.input_values) > 2 else None
                    if weight_name in graph.initializers and (
                            bias_name is None or bias_name in graph.initializers):
                        return original(node, graph)
                    attrs = node.attributes
                    padding, pad_module = onnx_auto_pad_to_torch_padding(
                        onnx_padding=attrs.get("pads", [0, 0, 0, 0]),
                        auto_pad=attrs.get("auto_pad", "NOTSET"))
                    if pad_module is not None:
                        raise NotImplementedError("dynamic conv with asymmetric pad")
                    module = DynamicConv2d(
                        op == "ConvTranspose", attrs.get("strides", [1, 1]), padding,
                        attrs.get("dilations", [1, 1]), attrs.get("group", 1),
                        attrs.get("output_padding", [0, 0]))
                    return OperationConverterResult(
                        torch_module=module,
                        onnx_mapping=OnnxMapping(inputs=tuple(node.input_values),
                                                 outputs=node.output_values))
                return converter

            registry._CONVERTER_REGISTRY[desc] = make_conv()

    class DynamicPad(nn.Module):
        def __init__(self, mode="constant"):
            super().__init__()
            self.mode = mode

        def forward(self, x, pads, constant_value=0.0):
            from onnx2torch.node_converters.pad import (
                _onnx_padding_to_torch, _torch_padding_to_mode_format)
            torch_pads = _onnx_padding_to_torch([int(v) for v in pads.tolist()])
            torch_pads = _torch_padding_to_mode_format(torch_pads, self.mode)
            value = float(constant_value) if torch.is_tensor(constant_value) else constant_value
            return F.pad(x, mode=self.mode, pad=torch_pads, value=value)

    from onnx2torch.node_converters.pad import _onnx_to_torch_mode
    for version in (11, 13, 18):
        desc = registry.OperationDescription(domain="", operation_type="Pad", version=version)

        def make_pad():
            def converter(node, graph):
                mode = _onnx_to_torch_mode(node.attributes.get("mode", "constant"))
                return OperationConverterResult(
                    torch_module=DynamicPad(mode),
                    onnx_mapping=OnnxMapping(inputs=tuple(node.input_values),
                                             outputs=node.output_values))
            return converter

        registry._CONVERTER_REGISTRY[desc] = make_pad()

    class PairwiseMinMax(nn.Module):
        def __init__(self, op):
            super().__init__()
            self.op = op

        def forward(self, *tensors):
            out = tensors[0]
            for tensor in tensors[1:]:
                out = torch.maximum(out, tensor) if self.op == "Max" else torch.minimum(out, tensor)
            return out

    for op in ("Max", "Min"):
        for version in (8, 12, 13):
            desc = registry.OperationDescription(domain="", operation_type=op, version=version)

            def make_minmax(op=op):
                def converter(node, graph):
                    return OperationConverterResult(
                        torch_module=PairwiseMinMax(op),
                        onnx_mapping=OnnxMapping(inputs=tuple(node.input_values),
                                                 outputs=node.output_values))
                return converter

            registry._CONVERTER_REGISTRY[desc] = make_minmax()

    class ConstantOfShapeOnes(nn.Module):
        def __init__(self, value=None):
            super().__init__()
            if value is None:
                value = torch.tensor(0.0)
            self.register_buffer("value", value)

        def forward(self, shape):
            size = tuple(int(v) for v in shape.tolist())
            return torch.ones(size, dtype=self.value.dtype) * self.value

    desc = registry.OperationDescription(domain="", operation_type="ConstantOfShape", version=9)

    def constant_of_shape(node, graph):
        value = node.attributes["value"].to_torch() if "value" in node.attributes else None
        return OperationConverterResult(
            torch_module=ConstantOfShapeOnes(value),
            onnx_mapping=OnnxMapping(inputs=tuple(node.input_values),
                                     outputs=node.output_values))

    registry._CONVERTER_REGISTRY[desc] = constant_of_shape

    from onnx2torch.node_converters.reduce import OnnxReduceSumStaticAxes

    def reduce_sum_forward(self, input_tensor):
        axes = self._axes
        if axes is None or len(axes) == 0:
            if not self._keepdims:
                return torch.sum(input_tensor)
            axes = list(range(input_tensor.dim()))
        return torch.sum(input_tensor, dim=tuple(axes), keepdim=bool(self._keepdims))

    OnnxReduceSumStaticAxes.forward = reduce_sum_forward


def convert_to_coreml(onnx_path: Path, name: str,
                      inputs: list[tuple[str, tuple[int, ...]]],
                      outputs: list[str],
                      precision: str = "float16") -> Path:
    """ONNX -> PyTorch (onnx2torch) -> CoreML mlprogram, float16."""
    import coremltools as ct
    import torch
    from onnx2torch import convert as onnx_to_torch

    print(f"  converting {name}: ONNX -> PyTorch")
    install_onnx2torch_patches()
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
    elif name == "hyperswap_1b_256":
        source = np.zeros((1, 512), dtype=np.float32)
        source[0, 0] = 1.0
        out = model.predict({
            "source": source,
            "target": np.zeros((1, 3, 256, 256), dtype=np.float32),
        })
        output = np.asarray(out["output"])
        mask = np.asarray(out["mask"])
        print(f"    hyperswap output shape {output.shape} "
              f"min {output.min():.3f} max {output.max():.3f}; "
              f"mask shape {mask.shape} min {mask.min():.3f} max {mask.max():.3f}")
        if (output.shape != (1, 3, 256, 256) or mask.shape != (1, 1, 256, 256)
                or not np.isfinite(output).all() or not np.isfinite(mask).all()):
            raise SystemExit("hyperswap_1b_256 validation failed: bad output/mask")
    elif name == "xseg_3":
        out = model.predict({"input": np.zeros((1, 256, 256, 3), dtype=np.float32)})
        output = np.asarray(out["output"])
        print(f"    xseg output shape {output.shape} "
              f"min {output.min():.3f} max {output.max():.3f}")
        if output.shape != (1, 256, 256, 1) or not np.isfinite(output).all():
            raise SystemExit("xseg_3 validation failed: bad output")
    elif name == "hrffa":
        # Real-crop validation: HRFFA-style bbox-centered crop of the
        # all-face test photo (face scaled to 256/1.7 px, centered,
        # BGR [-1, 1]); derived 5 points must be plausible and ordered
        # eyes above nose above mouth. Zero-input shape checks would
        # not catch a wrong normalization/layout contract.
        from PIL import Image

        download(TEST_IMAGE_URLS["test-all-face.png"], DOWNLOADS / "test-all-face.png")
        face = Image.open(DOWNLOADS / "test-all-face.png").convert("RGB")
        face = face.resize((256, 256)).resize((151, 151))
        canvas = Image.new("RGB", (256, 256), (0, 0, 0))
        canvas.paste(face, ((256 - 151) // 2, (256 - 151) // 2))
        array = np.asarray(canvas).astype(np.float32)[:, :, ::-1]  # RGB -> BGR
        array = (array / 255.0 - 0.5) / 0.5
        out = model.predict({"input": np.transpose(array, (2, 0, 1))[None]})
        landmarks = np.asarray(out["landmarks"]).reshape(68, 2)
        eye_l = landmarks[36:42].mean(axis=0)
        eye_r = landmarks[42:48].mean(axis=0)
        nose = landmarks[30]
        mouth_l, mouth_r = landmarks[48], landmarks[54]
        print(f"    hrffa landmarks range {landmarks.min():.3f}..{landmarks.max():.3f} "
              f"eyeL {eye_l} eyeR {eye_r} nose {nose} mouth {mouth_l} {mouth_r}")
        plausible = (
            np.isfinite(landmarks).all()
            and landmarks.min() > -0.25 and landmarks.max() < 1.25
            and eye_l[1] < nose[1] < min(mouth_l[1], mouth_r[1])
            and eye_l[0] < nose[0] < eye_r[0]
            and abs(eye_r[0] - eye_l[0]) > 0.1)
        if not plausible:
            raise SystemExit("hrffa validation failed: implausible landmarks")
    elif name == "gpen_bfr_256":
        out = model.predict({"input": np.zeros((1, 3, 256, 256), dtype=np.float32)})
        output = np.asarray(out["output"])
        print(f"    gpen output shape {output.shape} "
              f"min {output.min():.3f} max {output.max():.3f}")
        if output.shape != (1, 3, 256, 256) or not np.isfinite(output).all():
            raise SystemExit("gpen_bfr_256 validation failed: bad output")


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
    extra_onnx = {filename: download_first(urls, DOWNLOADS / filename)
                  for filename, urls in EXTRA_MODELS.items()}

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
        ("hyperswap_1b_256", prepare_hyperswap(extra_onnx["hyperswap_1b_256.onnx"]),
         [("source", (1, 512)), ("target", (1, 3, 256, 256))], ["output", "mask"], "float16"),
        ("xseg_3", prepare_xseg(extra_onnx["xseg_3.onnx"]),
         [("input", (1, 256, 256, 3))], ["output"], "float16"),
        ("gpen_bfr_256", prepare_gpen(extra_onnx["gpen_bfr_256.onnx"]),
         [("input", (1, 3, 256, 256))], ["output"], "float16"),
        ("hrffa", prepare_hrffa(extra_onnx["hrffa.onnx"]),
         [("input", (1, 3, 256, 256))], ["landmarks"], "float16"),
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
