"""Search dashcam photos by text with CLIP, and score it against BDD100K's human labels.

  python search.py index                          # embed the 2,000 photos once
  python yolo.py index                            # save all detector boxes for hybrid search
  python search.py find "a bus in the rain" --top-k 10
  python search.py find "a bus in the rain" --compose --top-k 10
  python search.py find "a red car and a wet road" --compose
  python search.py find "a bus in the rain" --hybrid --candidates 100 --top-k 10
  python search.py find "a bus in the rain" --hybrid --scene rainy --top-k 10
  python search.py eval --hybrid                  # compare all three rankings
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import yolo

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
INDEX = Path("data/index.pt")
RERANK_K = 50

# Only prompts in the same group compete for probability mass.
SCENE_PROMPTS = {
    "weather": {
        "rainy": "a dashcam photo of driving in the rain",
        "snowy": "a dashcam photo of driving in the snow",
        "clear": "a dashcam photo of driving in clear weather",
    },
    "timeofday": {
        "night": "a dashcam photo of driving at night",
        "daytime": "a dashcam photo of driving in the daytime",
        "dawn/dusk": "a dashcam photo of driving at dawn or dusk",
    },
}
SCENE_GROUP = {label: group for group, prompts in SCENE_PROMPTS.items() for label in prompts}

# Ranking uses text and images only. Human annotations are for evaluation and display.
COMPOSITIONS = {
    "a photo of a highway at night": ("a photo of a highway", "a photo of a street at night"),
    "a photo of a snowy residential street": ("a photo of a snowy street", "a photo of a residential street"),
    "a photo of a rainy street at night": ("a photo of driving in the rain", "a photo of a street at night"),
    "a photo of a rider and a bicycle": ("a photo of a rider", "a photo of a bicycle"),
    "a bus in the rain": ("a photo of a bus on the road", "a photo of driving in the rain"),
}

# The annotations identify objects, not actions or which rider is on which vehicle.
QUERIES = {
    "a photo of a snowy street": lambda r: r["weather"] == "snowy",
    "a photo of driving in the rain": lambda r: r["weather"] == "rainy",
    "a photo of a street at night": lambda r: r["timeofday"] == "night",
    "a photo of the road at dawn or dusk": lambda r: r["timeofday"] == "dawn/dusk",
    "a photo of a highway": lambda r: r["scene"] == "highway",
    "a photo of a residential street": lambda r: r["scene"] == "residential",
    "a photo of a highway at night": lambda r: r["scene"] == "highway" and r["timeofday"] == "night",
    "a photo of a snowy residential street": lambda r: r["weather"] == "snowy" and r["scene"] == "residential",
    "a photo of a rainy street at night": lambda r: r["weather"] == "rainy" and r["timeofday"] == "night",
    "a photo of a bus on the road": lambda r: "bus" in r["objects"]["category"],
    "a photo of a rider and a bicycle": lambda r: {"rider", "bike"}.issubset(r["objects"]["category"]),
    "a photo of a pedestrian": lambda r: "person" in r["objects"]["category"],
    "a bus in the rain": lambda r: r["weather"] == "rainy" and "bus" in r["objects"]["category"],
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("index", help="Build the image index")
    find = commands.add_parser("find", help="Search images with a text query")
    find.add_argument("query", type=str.strip)
    find.add_argument("--top-k", type=int, default=5, help="Maximum results to show (default: 5)")
    method = find.add_mutually_exclusive_group()
    method.add_argument("--compose", action="store_true", help=(
        f"Rerank the top {RERANK_K} using two conditions. Use 'X and Y' or a preset: "
        + "; ".join(COMPOSITIONS)
    ))
    method.add_argument("--hybrid", action="store_true", help=(
        "Promote YOLO matches in the CLIP candidate pool. Supported objects: "
        + ", ".join(yolo.CLASSES.values())
    ))
    find.add_argument("--scene", choices=SCENE_GROUP, help=(
        "With --hybrid, rank within each YOLO group by the requested weather or time of day"
    ))
    evaluation = commands.add_parser("eval", help="Evaluate the fixed queries against human labels")
    evaluation.add_argument("--hybrid", action="store_true", help="Also benchmark CLIP + YOLO")
    for command in (find, evaluation):
        command.add_argument("--candidates", type=int, help=f"CLIP pool size for --hybrid (default: {RERANK_K})")
        command.add_argument("--threshold", type=float,
                             help=f"Minimum YOLO confidence for --hybrid (default: {yolo.THRESHOLD})")
    args = parser.parse_args()
    if args.cmd in ("find", "eval"):
        if args.candidates is None:
            args.candidates = RERANK_K
        elif not args.hybrid or args.candidates < 1:
            parser.error("--candidates requires --hybrid and a positive integer")
        if args.threshold is None:
            args.threshold = yolo.THRESHOLD
        elif not args.hybrid or not 0 < args.threshold <= 1:
            parser.error("--threshold requires --hybrid and a number in (0, 1]")
    if args.cmd == "find":
        if not args.query:
            find.error("query must not be blank")
        if args.top_k < 1:
            find.error("--top-k must be a positive integer")
        if args.scene and (not args.hybrid or not yolo.requested_objects(args.query)):
            find.error("--scene requires --hybrid and a supported object in the query")
        args.parts = ()
        if args.compose:
            query = " ".join(args.query.lower().split())
            args.parts = COMPOSITIONS.get(query) or tuple(query.split(" and "))
            if len(args.parts) != 2:
                find.error("--compose needs a preset or two phrases separated by ' and ' (see find --help)")
    return args


def load():
    return CLIPModel.from_pretrained("model").to(DEV).eval(), CLIPProcessor.from_pretrained("model")


def load_index(sample_hash, count):
    rebuild = "Run 'python3 search.py index' to rebuild it."
    if not INDEX.is_file():
        raise SystemExit(f"Missing image index. {rebuild}")
    saved = torch.load(INDEX, weights_only=True)
    if not isinstance(saved, dict) or saved.get("sample_hash") != sample_hash:
        raise SystemExit(f"Index is outdated or does not match data/sample.json. {rebuild}")
    idx = saved.get("embeddings")
    if not isinstance(idx, torch.Tensor) or idx.ndim != 2 or len(idx) != count:
        raise SystemExit(f"Invalid image index. {rebuild}")
    return idx


@torch.inference_mode()
def embed_images(model, proc, rows, batch=32):
    out = []
    for i in range(0, len(rows), batch):
        ims = [Image.open("data/images/" + r["file_name"]).convert("RGB") for r in rows[i:i + batch]]
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to(DEV)
        out.append(model.visual_projection(model.vision_model(pixel_values=px).pooler_output).cpu())
    return F.normalize(torch.cat(out), dim=-1)


@torch.inference_mode()
def embed_text(model, proc, texts):
    t = proc(text=texts, return_tensors="pt", padding=True).to(DEV)
    h = model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output
    return F.normalize(model.text_projection(h).cpu(), dim=-1)


@torch.inference_mode()
def scene_probabilities(model, proc, idx, group):
    """Relative CLIP scores across competing scene prompts, one distribution per image."""
    prompts = SCENE_PROMPTS[group]
    similarities = embed_text(model, proc, list(prompts.values())) @ idx.T
    logits = similarities * model.logit_scale.float().cpu().exp()
    return dict(zip(prompts, logits.softmax(dim=0)))


def rank(scores, components=()):
    order = scores.argsort(descending=True)
    if not components:
        return order

    # Different prompts have different cosine ranges. Compare each to its own
    # distribution over the entire index, then prioritize the weaker match.
    sims = torch.stack(components)
    std = sims.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-8)
    z = (sims - sims.mean(dim=1, keepdim=True)) / std
    candidates = order[:RERANK_K]
    weakest = z[:, candidates].amin(dim=0)
    reranked = candidates[weakest.argsort(descending=True, stable=True)]
    return torch.cat((reranked, order[RERANK_K:]))


def hybrid_rank(order, detections, targets, pool_size=RERANK_K, scene_scores=None, threshold=yolo.THRESHOLD):
    """Order by object match, then optional scene score, then original CLIP rank."""
    if not targets:
        return order
    candidates = order[:pool_size]
    if scene_scores is not None:
        # The stable partition below preserves this order inside both groups.
        candidates = candidates[scene_scores[candidates].argsort(descending=True, stable=True)]
    mask = torch.stack([detections[name][candidates] >= threshold for name in targets]).all(dim=0)
    return torch.cat((candidates[mask], candidates[~mask], order[pool_size:]))


def average_precision(hits):
    hits = hits.float()
    prec = hits.cumsum(0) / torch.arange(1, len(hits) + 1)
    return (prec * hits).sum().item() / max(hits.sum().item(), 1)


def find(rows, scores, top_k, components=(), targets=(), pool_size=RERANK_K, scene_scores=None,
         threshold=yolo.THRESHOLD):
    order = rank(scores, components)
    if targets:
        detections = yolo.load_scores([r["file_name"] for r in rows])
        order = hybrid_rank(order, detections, targets, pool_size, scene_scores, threshold)
    for position, i in enumerate(order[:top_k]):
        r = rows[i]
        objects = ", ".join(sorted(set(r["objects"]["category"]))) or "none"
        line = f"{scores[i]:.3f} {r['file_name']} {r['weather']}, {r['scene']}, {r['timeofday']} | objects: {objects}"
        if targets and position < pool_size:
            line += " | YOLO: " + ", ".join(f"{name}={detections[name][i]:.3f}" for name in targets)
            if scene_scores is not None:
                line += f" | scene score: {scene_scores[i]:.3f}"
        print(line)


def metrics(hits):
    return dict(p10=hits[:10].float().mean().item(), ap=average_precision(hits))


def mean_metrics(results, keys=("p10", "ap")):
    return {k: sum(r[k] for r in results) / len(results) for k in keys}


def evaluate(rows, sims, hybrid=False, pool_size=RERANK_K, threshold=yolo.THRESHOLD):
    res = []
    if hybrid:
        detections = yolo.load_scores([r["file_name"] for r in rows])
    for q, ok in QUERIES.items():
        relevant = torch.tensor([ok(r) for r in rows])
        baseline = rank(sims[q])
        base = metrics(relevant[baseline])
        chance = relevant.float().mean().item()
        matches = int(relevant.sum())
        result = dict(query=q, matches=matches, chance=chance, **base)
        line = f"{q:46s} n={matches:4d} chance={chance:.3f} P@10={base['p10']:.2f} AP={base['ap']:.3f}"
        if q in COMPOSITIONS:
            parts = COMPOSITIONS[q]
            order = rank(sims[q], tuple(sims[p] for p in parts))
            composed = metrics(relevant[order])
            result.update(parts=parts, composed=composed)
            line += f" | composed P@10={composed['p10']:.2f} AP={composed['ap']:.3f}"
        if hybrid:
            targets = yolo.requested_objects(q)
            order = hybrid_rank(baseline, detections, targets, pool_size, threshold=threshold)
            detected = metrics(relevant[order])
            result.update(targets=targets, hybrid=detected)
            if targets:
                line += f" | hybrid P@10={detected['p10']:.2f} AP={detected['ap']:.3f}"
            else:
                line += " | hybrid: baseline (no object)"
        print(line)
        res.append(result)

    mean = mean_metrics(res, ("chance", "p10", "ap"))
    paired = [r for r in res if "composed" in r]
    comparison = dict(count=len(paired), rerank_k=RERANK_K, baseline=mean_metrics(paired),
                      composed=mean_metrics([r["composed"] for r in paired]))
    report = dict(queries=res, mean=mean, comparison=comparison)
    if hybrid:
        comparison["hybrid"] = mean_metrics([r["hybrid"] for r in paired])
        objects = [r for r in res if r["targets"]]
        report["detector"] = dict(model="YOLOv10m", revision=yolo.REVISION, threshold=threshold,
                                  candidates=pool_size)
        report["object_comparison"] = dict(count=len(objects), baseline=mean_metrics(objects),
                                           hybrid=mean_metrics([r["hybrid"] for r in objects]))
    print(f"Baseline ({len(res)} queries): P@10={mean['p10']:.3f} mAP={mean['ap']:.3f}")
    for method in ("baseline", "composed", "hybrid"):
        if method not in comparison:
            continue
        m = comparison[method]
        print(f"{method} ({len(paired)} multi-condition queries): P@10={m['p10']:.3f} mAP={m['ap']:.3f}")
    if hybrid:
        for method in ("baseline", "hybrid"):
            m = report["object_comparison"][method]
            print(f"{method} ({len(objects)} object queries): P@10={m['p10']:.3f} mAP={m['ap']:.3f}")
    with open("data/results.json", "w") as f:
        json.dump(report, f, indent=1)


def load_sample():
    # Index row i must refer to the same photo as sample row i.
    sample = Path("data/sample.json").read_bytes()
    return json.loads(sample), hashlib.sha256(sample).hexdigest()


def main():
    args = parse_args()
    rows, sample_hash = load_sample()
    if args.cmd == "index":
        model, proc = load()
        embeddings = embed_images(model, proc, rows)
        torch.save({"sample_hash": sample_hash, "embeddings": embeddings}, INDEX)
        return

    idx = load_index(sample_hash, len(rows))
    args.candidates = min(args.candidates, len(rows))
    model, proc = load()
    if args.cmd == "find":
        scores, *components = embed_text(model, proc, [args.query, *args.parts]) @ idx.T
        if components:
            print(f"Reranked top {RERANK_K} by {' AND '.join(args.parts)}. Scores show original CLIP similarity.")
        targets = yolo.requested_objects(args.query) if args.hybrid else ()
        if targets:
            print(f"CLIP top {args.candidates}: promoting YOLO detections ({' AND '.join(targets)} >= {args.threshold}). "
                  "First score: CLIP similarity. Objects: human labels.")
        elif args.hybrid:
            print("No supported object in query; using the original CLIP ranking.")
        scene_scores = None
        if args.scene:
            group = SCENE_GROUP[args.scene]
            scene_scores = scene_probabilities(model, proc, idx, group)[args.scene]
            print(f"Within each YOLO group: CLIP score for {args.scene} among {', '.join(SCENE_PROMPTS[group])}.")
        find(rows, scores, args.top_k, components, targets, args.candidates, scene_scores, args.threshold)
    elif args.cmd == "eval":
        prompts = list(QUERIES)
        for parts in COMPOSITIONS.values():
            prompts.extend(p for p in parts if p not in prompts)
        sims = embed_text(model, proc, prompts) @ idx.T
        evaluate(rows, dict(zip(prompts, sims)), hybrid=args.hybrid, pool_size=args.candidates,
                 threshold=args.threshold)


if __name__ == "__main__":
    main()
