"""Benchmark warm hybrid search with precomputed YOLO detections."""
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

import search
import yolo

SIZES = (25, 50, 100, 200, 400)
REPEATS = 5


def main():
    rows, sample_hash = search.load_sample()
    if len(rows) < max(SIZES):
        raise SystemExit(f"This sweep requires at least {max(SIZES)} images.")
    sizes = SIZES + (len(rows),) if len(rows) > max(SIZES) else SIZES
    idx = search.load_index(sample_hash, len(rows))
    model, proc = search.load()
    queries = [q for q in search.QUERIES if yolo.requested_objects(q)]

    start = perf_counter()
    detections = yolo.load_scores([r["file_name"] for r in rows])
    load_seconds = perf_counter() - start
    print(f"Detection index load and class maxima: {load_seconds * 1000:.2f} ms")
    # Warm the text encoder and ranking operations before timing queries.
    warm = (search.embed_text(model, proc, [queries[0]]) @ idx.T)[0]
    search.hybrid_rank(search.rank(warm), detections, yolo.requested_objects(queries[0]))
    runs = {k: [] for k in sizes}
    for i, query in enumerate(queries):
        relevant = torch.tensor([search.QUERIES[query](r) for r in rows])
        total = int(relevant.sum())
        targets = yolo.requested_objects(query)
        # Rotate sizes so the same budget isn't always first or last.
        for k in sizes[i:] + sizes[:i]:
            timings = []
            for _ in range(REPEATS):
                start = perf_counter()
                scores = (search.embed_text(model, proc, [query]) @ idx.T)[0]
                baseline = search.rank(scores)
                order = search.hybrid_rank(baseline, detections, targets, k)
                timings.append(perf_counter() - start)
            seconds = mean(timings)

            reachable = int(relevant[baseline[:k]].sum())
            result = search.metrics(relevant[order])
            runs[k].append(dict(query=query, relevant=total, reachable=reachable,
                                recall=reachable / total if total else 0.0, seconds=seconds,
                                trials_seconds=timings, **result))
            print(f"{query:38s} K={k:3d} reachable={reachable}/{total} "
                  f"P@10={result['p10']:.2f} AP={result['ap']:.3f} {seconds * 1000:.2f} ms", flush=True)

    summary = []
    for k, results in runs.items():
        metrics = search.mean_metrics(results)
        seconds = mean(r["seconds"] for r in results)
        summary.append(dict(candidates=k, mean_seconds=seconds, **metrics, queries=results))
        print(f"K={k:4d} mean P@10={metrics['p10']:.3f} mAP={metrics['ap']:.3f} mean={seconds * 1000:.2f} ms")

    report = dict(sample_hash=sample_hash, images=len(rows), clip_device=search.DEV,
                  detection_load_seconds=load_seconds, repeats=REPEATS,
                  yolo_revision=yolo.REVISION, threshold=yolo.THRESHOLD, results=summary)
    # Preserve the original on-demand benchmark for comparison.
    Path("data/indexed_sweep.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
