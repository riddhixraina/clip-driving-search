"""Evaluate three-way weather classification, then the fixed scene retrieval experiment."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

import search
import yolo

POOL_SIZE = 50
METHODS = ("clip", "hybrid", "scene_aware")
# Fixed before scoring. The object label is for evaluation only; YOLO targets
# are parsed from query text, exactly as in `search.py find --hybrid`.
QUERIES = (
    ("a bus in the rain", "bus", "rainy"),
    ("a bus in the snow", "bus", "snowy"),
    ("a pedestrian in the rain", "person", "rainy"),
    ("a pedestrian in the snow", "person", "snowy"),
    ("a truck in the rain", "truck", "rainy"),
    ("a truck in the snow", "truck", "snowy"),
    ("a bus at night", "bus", "night"),
)


def weather_report(rows, probabilities):
    labels = list(probabilities)
    predictions = torch.stack(list(probabilities.values())).argmax(dim=0).tolist()
    matrix = {actual: dict.fromkeys(labels, 0) for actual in labels}
    excluded = Counter()
    for row, prediction in zip(rows, predictions, strict=True):
        actual = row["weather"]
        if actual in matrix:
            matrix[actual][labels[prediction]] += 1
        else:
            # Do not turn undefined, overcast or other weather into negatives for clear.
            excluded[actual] += 1

    totals = {label: sum(counts.values()) for label, counts in matrix.items()}
    correct = sum(matrix[label][label] for label in labels)
    scored = sum(totals.values())
    recall = {label: matrix[label][label] / n for label, n in totals.items() if n}
    if not scored:
        raise SystemExit("No images have a rainy, snowy or clear label.")
    print(f"Weather: {correct}/{scored} correct ({correct/scored:.1%}); "
          f"{len(rows)} predicted, excluded from accuracy: {dict(excluded)}")
    print("actual -> predicted:", *labels)
    for label, counts in matrix.items():
        print(f"{label:8s}", *counts.values())
    return dict(predicted=len(rows), scored=scored, excluded=dict(excluded), correct=correct,
                accuracy=correct / scored, balanced_accuracy=mean(recall.values()),
                majority_baseline=max(totals.values()) / scored, recall=recall, confusion=matrix)


def retrieval_report(rows, model, proc, idx, scenes):
    filenames = [row["file_name"] for row in rows]
    detections = yolo.load_scores(filenames)
    results = []
    for query, obj, scene in QUERIES:
        group = search.SCENE_GROUP[scene]
        targets = yolo.requested_objects(query)
        scores = (search.embed_text(model, proc, [query]) @ idx.T)[0]
        clip = search.rank(scores)
        orders = {
            "clip": clip,
            "hybrid": search.hybrid_rank(clip, detections, targets, POOL_SIZE),
            "scene_aware": search.hybrid_rank(clip, detections, targets, POOL_SIZE, scenes[scene]),
        }
        # As in the original benchmark, keep all images in the ranking. Only
        # explicit matches for both the object and the requested scene count.
        relevant = torch.tensor([obj in r["objects"]["category"] and r[group] == scene for r in rows])
        result = dict(query=query, scene=scene, targets=targets, matches=int(relevant.sum()),
                      reachable=int(relevant[clip[:POOL_SIZE]].sum()))
        for name, order in orders.items():
            result[name] = search.metrics(relevant[order])
            result[name]["top10"] = [filenames[i] for i in order[:10].tolist()]
        results.append(result)
        print(f"{query:26s} n={result['matches']:3d} " + " | ".join(
            f"{m} P@10={result[m]['p10']:.2f} AP={result[m]['ap']:.3f}" for m in METHODS
        ), flush=True)

    means = {m: search.mean_metrics([r[m] for r in results]) for m in METHODS}
    for name, scores in means.items():
        print(f"{name}: mean P@10={scores['p10']:.3f} mAP={scores['ap']:.3f}")
    return dict(candidates=POOL_SIZE, threshold=yolo.THRESHOLD, yolo_revision=yolo.REVISION,
                queries=results, mean=means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather-only", action="store_true", help="Print the confusion matrix without loading detections")
    args = parser.parse_args()
    rows, sample_hash = search.load_sample()
    idx = search.load_index(sample_hash, len(rows))
    model, proc = search.load()
    weather = search.scene_probabilities(model, proc, idx, "weather")
    report = dict(sample_hash=sample_hash, prompts=search.SCENE_PROMPTS,
                  weather=weather_report(rows, weather))
    if args.weather_only:
        return
    scenes = weather | search.scene_probabilities(model, proc, idx, "timeofday")
    report["retrieval"] = retrieval_report(rows, model, proc, idx, scenes)
    Path("data/scene_results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
