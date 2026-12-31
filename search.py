"""Search dashcam photos by text with CLIP, and score it against BDD100K's human labels.

  python search.py index                          # embed the 2,000 photos once
  python search.py find "a bus in the rain" --top-k 10
  python search.py find "a bus in the rain" --compose --top-k 10
  python search.py find "a red car and a wet road" --compose
  python search.py find "a bus in the rain" --hybrid --top-k 10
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
        f"Promote YOLO matches in the top {RERANK_K} CLIP results. Supported objects: "
        + ", ".join(yolo.CLASSES.values())
    ))
    evaluation = commands.add_parser("eval", help="Evaluate the fixed queries against human labels")
    evaluation.add_argument("--hybrid", action="store_true", help="Also benchmark CLIP + YOLO")
    args = parser.parse_args()
    if args.cmd == "find":
        if not args.query:
            find.error("query must not be blank")
        if args.top_k < 1:
            find.error("--top-k must be a positive integer")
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


def hybrid_rank(order, filenames, targets):
    """Promote candidates with every requested object, keeping CLIP order within each group."""
    if not targets:
        return order
    candidates = order[:RERANK_K]
    matches = []
    for i in candidates.tolist():
        detected = yolo.detect(filenames[i])
        matches.append(all(detected.get(name, 0) >= yolo.THRESHOLD for name in targets))
    mask = torch.tensor(matches, dtype=torch.bool)
    return torch.cat((candidates[mask], candidates[~mask], order[RERANK_K:]))


def average_precision(hits):
    hits = hits.float()
    prec = hits.cumsum(0) / torch.arange(1, len(hits) + 1)
    return (prec * hits).sum().item() / max(hits.sum().item(), 1)


def find(rows, scores, top_k, components=(), targets=()):
    order = rank(scores, components)
    if targets:
        order = hybrid_rank(order, [r["file_name"] for r in rows], targets)
    for position, i in enumerate(order[:top_k]):
        r = rows[i]
        objects = ", ".join(sorted(set(r["objects"]["category"]))) or "none"
        line = f"{scores[i]:.3f} {r['file_name']} {r['weather']}, {r['scene']}, {r['timeofday']} | objects: {objects}"
        if targets and position < RERANK_K:
            detected = yolo.detect(r["file_name"])
            line += " | YOLO: " + ", ".join(f"{name}={detected.get(name, 0):.3f}" for name in targets)
        print(line)


def metrics(hits):
    return dict(p10=hits[:10].float().mean().item(), ap=average_precision(hits))


def mean_metrics(results, keys=("p10", "ap")):
    return {k: sum(r[k] for r in results) / len(results) for k in keys}


def evaluate(rows, sims, hybrid=False):
    res = []
    filenames = [r["file_name"] for r in rows]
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
            order = hybrid_rank(baseline, filenames, targets)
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
        report["detector"] = dict(model="YOLOv10m", revision=yolo.REVISION, threshold=yolo.THRESHOLD)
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


def main():
    args = parse_args()
    # Index row i must refer to the same photo as sample row i.
    sample = Path("data/sample.json").read_bytes()
    sample_hash = hashlib.sha256(sample).hexdigest()
    rows = json.loads(sample)
    if args.cmd == "index":
        model, proc = load()
        embeddings = embed_images(model, proc, rows)
        torch.save({"sample_hash": sample_hash, "embeddings": embeddings}, INDEX)
        return

    idx = load_index(sample_hash, len(rows))
    model, proc = load()
    if args.cmd == "find":
        scores, *components = embed_text(model, proc, [args.query, *args.parts]) @ idx.T
        if components:
            print(f"Reranked top {RERANK_K} by {' AND '.join(args.parts)}. Scores show original CLIP similarity.")
        targets = yolo.requested_objects(args.query) if args.hybrid else ()
        if targets:
            print(f"CLIP top {RERANK_K}: promoting YOLO detections ({' AND '.join(targets)} >= {yolo.THRESHOLD}). "
                  "First score: CLIP similarity. Objects: human labels.")
        elif args.hybrid:
            print("No supported object in query; using the original CLIP ranking.")
        find(rows, scores, args.top_k, components, targets)
    elif args.cmd == "eval":
        prompts = list(QUERIES)
        for parts in COMPOSITIONS.values():
            prompts.extend(p for p in parts if p not in prompts)
        sims = embed_text(model, proc, prompts) @ idx.T
        evaluate(rows, dict(zip(prompts, sims)), hybrid=args.hybrid)


if __name__ == "__main__":
    main()
