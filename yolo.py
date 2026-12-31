"""Download YOLOv10m with `python3 yolo.py`; build the box index with `python3 yolo.py index`."""
import argparse
import hashlib
import json
import re
from functools import cache
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageOps

MODEL_DIR = Path("model/yolov10m")
WEIGHTS = MODEL_DIR / "onnx/model.onnx"
REVISION = "ccbc5b387ba1bf7352fdd75c6fc2fec4220d6486"
INDEX = Path("data/detections.pt")
FORMAT = "coco-xyxy-pixels-v1"
THRESHOLD = 0.25

# Road-related COCO classes. A person and bicycle do not prove someone is riding.
CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus",
    6: "train", 7: "truck", 9: "traffic light", 11: "stop sign",
}
ALIASES = {
    "person": r"people|persons?|pedestrians?|riders?",
    "bicycle": r"bicycles?|bikes?",
    "bus": r"bus(?:es)?",
}


def requested_objects(query):
    """Recognize positive mentions of supported objects, not arbitrary logic."""
    text = " ".join(query.lower().split())
    return tuple(name for name in CLASSES.values()
                 if re.search(r"\b(?:" + ALIASES.get(name, name + "s?") + r")\b", text))


@cache
def session():
    if not WEIGHTS.is_file():
        raise SystemExit("Missing YOLO weights. Run 'python3 yolo.py' first.")
    try:
        import onnxruntime as ort
    except ImportError:
        raise SystemExit("Detection indexing requires 'python3 -m pip install onnxruntime'.") from None

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(WEIGHTS), options, providers=["CPUExecutionProvider"])


def detect_boxes(image_bytes):
    """All 300 outputs, including low scores, in original-image pixel coordinates."""
    with Image.open(BytesIO(image_bytes)) as image:
        width, height = image.size
        resized = ImageOps.contain(image.convert("RGB"), (640, 640), Image.Resampling.BILINEAR)
    left, top = round((640 - resized.width) / 2), round((640 - resized.height) / 2)
    padded = Image.new("RGB", (640, 640), (114, 114, 114))
    padded.paste(resized, (left, top))
    pixels = np.asarray(padded, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    boxes = session().run(None, {"images": pixels})[0][0]
    # Undo letterboxing without discarding predictions that extend into padding.
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) * (width / resized.width)
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) * (height / resized.height)
    return torch.from_numpy(boxes), (width, height)


def read_index():
    if not INDEX.is_file():
        return None
    saved = torch.load(INDEX, weights_only=True, map_location="cpu")
    if saved.get("revision") != REVISION or saved.get("format") != FORMAT:
        return None
    n = len(saved["filenames"])
    if saved["boxes"].shape != (n, 300, 6) or len(saved["sizes"]) != n or len(saved["hashes"]) != n:
        return None
    return saved


def build_index(filenames):
    start = perf_counter()
    previous = read_index()
    # Reuse predictions for unchanged JPEGs, even if the sample has been reordered.
    lookup = {digest: i for i, digest in enumerate(previous["hashes"])} if previous else {}
    boxes = torch.empty((len(filenames), 300, 6), dtype=torch.float32)
    sizes, hashes = [], []
    processed = 0
    for i, name in enumerate(filenames):
        image = (Path("data/images") / name).read_bytes()
        digest = hashlib.sha256(image).hexdigest()
        if digest in lookup:
            j = lookup[digest]
            boxes[i], size = previous["boxes"][j], previous["sizes"][j]
        else:
            boxes[i], size = detect_boxes(image)
            processed += 1
        sizes.append(size)
        hashes.append(digest)
        if (i + 1) % 250 == 0:
            print(f"{i + 1}/{len(filenames)} images ({perf_counter() - start:.1f}s)", flush=True)

    temp = INDEX.with_suffix(".pt.tmp")
    torch.save(dict(format=FORMAT, revision=REVISION, filenames=filenames, hashes=hashes,
                    sizes=sizes, boxes=boxes), temp)
    temp.replace(INDEX)
    elapsed = perf_counter() - start
    print(f"{INDEX}: {len(filenames)} images, {processed} inferred, {len(filenames)-processed} reused, "
          f"{boxes.shape[0] * boxes.shape[1]} boxes, {INDEX.stat().st_size:,} bytes in {elapsed:.2f}s")


def load_scores(filenames):
    """Derive class maxima from the saved boxes once, without loading ONNX or the images."""
    saved = read_index()
    if saved is None or saved["filenames"] != filenames:
        raise SystemExit("Missing or outdated detection index. Run 'python3 yolo.py index'.")
    boxes = saved["boxes"]
    # Each row is [x1, y1, x2, y2, confidence, COCO class ID]. Keep all 80 classes on disk.
    scores = torch.zeros((len(filenames), 80))
    scores.scatter_reduce_(1, boxes[:, :, 5].long(), boxes[:, :, 4], reduce="amax")
    return {name: scores[:, class_id] for class_id, name in CLASSES.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "index"], nargs="?", default="download")
    if parser.parse_args().command == "index":
        rows = json.loads(Path("data/sample.json").read_bytes())
        build_index([row["file_name"] for row in rows])
    else:
        from huggingface_hub import hf_hub_download

        hf_hub_download("onnx-community/yolov10m", "onnx/model.onnx",
                        revision=REVISION, local_dir=MODEL_DIR, token=False)
        session()
        print(f"YOLOv10m ready: {WEIGHTS}")
