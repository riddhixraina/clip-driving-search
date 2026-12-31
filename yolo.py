"""Local YOLOv10m inference. Run `python3 yolo.py` once to download the ONNX export."""
import re
from functools import cache, lru_cache
from pathlib import Path

MODEL_DIR = Path("model/yolov10m")
WEIGHTS = MODEL_DIR / "onnx/model.onnx"
REVISION = "ccbc5b387ba1bf7352fdd75c6fc2fec4220d6486"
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
        raise SystemExit("Hybrid search requires 'python3 -m pip install onnxruntime'.") from None

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(WEIGHTS), options, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=512)
def detect(filename):
    """Highest confidence per class, shared across overlapping candidate sets."""
    import numpy as np
    from PIL import Image, ImageOps

    detector = session()
    with Image.open(Path("data/images") / filename) as image:
        padded = ImageOps.pad(image.convert("RGB"), (640, 640),
                              method=Image.Resampling.BILINEAR, color=(114, 114, 114))
    pixels = np.asarray(padded, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    # This end-to-end export returns [x1, y1, x2, y2, confidence, COCO class].
    boxes = detector.run(None, {"images": pixels})[0][0]
    best = {}
    for confidence, class_id in boxes[:, 4:]:
        name = CLASSES.get(int(class_id))
        if name:
            best[name] = max(best.get(name, 0.0), float(confidence))
    return best


if __name__ == "__main__":
    from huggingface_hub import hf_hub_download

    hf_hub_download("onnx-community/yolov10m", "onnx/model.onnx",
                    revision=REVISION, local_dir=MODEL_DIR, token=False)
    session()
    print(f"YOLOv10m ready: {WEIGHTS}")
