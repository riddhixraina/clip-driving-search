# Search dashcam photos with CLIP and YOLO

Search 2,000 BDD100K driving images with a sentence. For **“a bus in the rain,”**
CLIP returned 2 images labeled both rainy and bus in the first 10 results.
Reranking with two CLIP prompts returned 4, and adding YOLO returned 7.
The search uses image pixels and text. Human labels are for scoring and display only.

## Three ways to search

```bash
python3 search.py find "a bus in the rain" --top-k 10
python3 search.py find "a bus in the rain" --compose --top-k 10
python3 search.py find "a bus in the rain" --hybrid --candidates 50 --top-k 10
```

1. **CLIP** embeds each image once. At search time, it ranks the images by cosine
   similarity to the full text query. The printed score is similarity, not a probability.
2. **Compositional CLIP** reranks the first 50 images using two prompts, such as
   “a photo of a bus on the road” and “a photo of driving in the rain.” It standardizes
   each prompt's scores across the index and ranks by the lower of the two scores.
   Use a preset from `find --help` or a query of the form `X and Y`.
3. **Hybrid CLIP + YOLOv10m** looks up saved detections for the first K images.
   Images where every requested object scores at least 0.25 come first. Each group keeps its
   original CLIP order. YOLO checks for a bus, not rain; CLIP handles the scene.
   If the query mentions no supported object, the ranking stays unchanged.

## Indexing detections

The first `python3 yolo.py index` run took **166.27 seconds (2 min 46 s)**
on an Apple M5 CPU using four ONNX Runtime threads. This measures the detection
pass through saving the file, excluding Python startup and CLIP indexing.
All 2,000 images required inference. The resulting `data/detections.pt` is
14.6 MB and stays local.

The index keeps all 300 predictions returned per image by this ONNX export:
600,000 rows of `[x1, y1, x2, y2, confidence, COCO class ID]`. Coordinates are
in original-image pixels, with resizing and padding reversed. Boxes that extend
outside the image are not clipped. Each image also has a filename, original
dimensions and content hash. No confidence or road-class filter is applied
when saving.

Search derives the maximum confidence per class when loading the index.
Changing the threshold does not require another detection pass:

```bash
python3 search.py find "a bus in the rain" --hybrid --threshold 0.5 --top-k 10
```

After adding or replacing photos, update `data/sample.json` as needed and rerun
both indexing commands. YOLO reuses predictions for identical image contents
and processes only new or changed images. The detector's COCO vocabulary is
fixed at indexing time. A different detector or class vocabulary requires new
inference; the current query parser recognizes a road-related subset of COCO.

## Why check 50 candidates?

`--candidates` controls how many CLIP results can be reranked. `--top-k` controls how many
results are printed. The two limits answer different questions: how many relevant
images are within reach, and how many make it to the first page?

| Candidates | Rainy buses in CLIP pool | Rainy bus P@10 | Rainy bus AP | Mean P@10 | mAP | On-demand YOLO | Indexed YOLO |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 6/28 | 50% | 0.287 | 70.0% | 0.318 | 2.12 s | 5.56 ms |
| **50** | **10/28** | **70%** | **0.321** | **82.5%** | **0.334** | **4.06 s** | **4.78 ms** |
| 100 | 20/28 | 70% | 0.411 | 82.5% | 0.361 | 8.18 s | 5.75 ms |
| 200 | 23/28 | 70% | 0.388 | 82.5% | 0.371 | 15.90 s | 4.88 ms |
| 400 | 24/28 | 70% | 0.373 | 82.5% | 0.399 | 32.23 s | 4.85 ms |
| 2,000 | 28/28 | 70% | 0.358 | 82.5% | 0.523 | Not measured | 4.90 ms |

**50 was the smallest pool tested that reached 82.5% mean P@10.** We chose this
default using the same four object queries reported here, not a held-out set.
No larger pool improved P@10 on any of them. Once 10 candidates pass the detector
threshold, later detections cannot displace them because the reranker preserves
CLIP order within the promoted group.

For deeper browsing, `--candidates 2000` reranks the whole sample. With stored
detections, mean search time was similar to K=50 and mAP rose from 0.334 to
0.523. Not every query benefited: rainy-bus AP peaked at K=100.

The means cover **four object queries**: bus, rider and bicycle, pedestrian,
and bus in rain. Both runs used warm models on the same Mac, CLIP on MPS, and
rotated the order of candidate sizes. Times include text encoding, ranking
and reranking. They **exclude CLI startup**, loading models and indexes,
evaluation and printing. Loading the detection index and computing class
maxima took another 14.87 ms once per process.

- [Original on-demand run](data/candidate_sweep.json): one trial per query
  and size, including image loading and CPU inference with an empty detection cache.
- [Indexed run](data/indexed_sweep.json): five trials per query and size,
  without opening JPEGs or running YOLO during search.

## Evaluation

```bash
python3 search.py eval --hybrid    # 13 queries, default candidate pool
python3 benchmark.py               # 120 warm searches using the saved detections
```

**P@10** is the fraction of the first ten results that match the human labels.
**AP** averages precision at each relevant rank across the full list; **mAP**
averages AP over the specified queries. Candidate recall counts the fraction
of all relevant images in the original CLIP pool, before YOLO runs.

On the [five multi-condition queries](data/results.json), mean P@10 was 62%
for CLIP, 46% for composition, and 80% for hybrid at K=50. Hybrid reused CLIP
unchanged for three of those five queries. On the four object queries, CLIP
scored 55% and hybrid scored 82.5%. These groups overlap.

All 13 prompts were used during development. Validate the choice of candidate
pool on new queries before making broader performance claims.

## Experiment: does a separate scene check help?

The original hybrid checks for objects but relies on the full query for weather.
The experiment asks CLIP to **choose between competing descriptions** of each
image. Unlike `--compose`, it doesn't standardize each prompt across images.
It applies CLIP's learned logit scale and a softmax across three prompts for
the same image. Scores are relative to those choices, not calibrated probabilities.

```bash
python3 scene_benchmark.py --weather-only
python3 scene_benchmark.py
python3 search.py find "a bus in the rain" --hybrid --scene rainy --top-k 10
```

### 1. Weather classification

CLIP scored all 2,000 photos. Before running the test, we limited accuracy to
the 1,385 photos labeled rainy, snowy or clear. We excluded 257 overcast, 217
undefined, 138 partly cloudy and 3 foggy photos rather than relabeling them.
Rows are BDD100K labels; columns are CLIP predictions.

| Actual | Rainy | Snowy | Clear | Recall |
| --- | ---: | ---: | ---: | ---: |
| Rainy | 118 | 4 | 23 | 81.4% |
| Snowy | 11 | 89 | 72 | 51.7% |
| Clear | 144 | 39 | 885 | 82.9% |

Accuracy was **78.8% (1,092/1,385)**. Always predicting clear would score 77.1%
because clear dominates this sample. Balanced accuracy, the mean of the three
recalls, was 72.0%. CLIP confused rain and snow 15 times, but called 72 of 172
snowy photos clear.

### 2. Retrieval on seven fixed queries

We fixed the prompts, queries and ranking rule before scoring. Rerunning with
the saved detections reproduced all 21 top-10 lists and the weather matrix.
Both hybrids
use the same first 50 CLIP results and YOLO threshold of 0.25. The scene-aware
variant still promotes object matches first, then sorts **within each group**
by the requested scene score, breaking ties by original CLIP rank. Positions
51–2,000 are unchanged. Night competes with daytime and dawn/dusk, not weather.
All images stay in retrieval; a hit requires both explicit labels.

Each method column shows **P@10 / AP**. The pool column counts relevant photos
in the original top 50 out of all relevant photos in the dataset.

| Query | In pool / total | CLIP | Hybrid | Scene-aware hybrid |
| --- | ---: | ---: | ---: | ---: |
| A bus in the rain | 10/28 | 20% / 0.237 | 70% / 0.321 | 70% / 0.314 |
| A bus in the snow | 3/18 | 20% / 0.142 | 30% / 0.157 | 30% / 0.188 |
| A pedestrian in the rain | 21/57 | 70% / 0.365 | 80% / 0.416 | 70% / 0.387 |
| A pedestrian in the snow | 13/60 | 50% / 0.264 | 60% / 0.289 | 80% / 0.318 |
| A truck in the rain | 21/45 | 40% / 0.344 | 80% / 0.443 | 60% / 0.400 |
| A truck in the snow | 10/55 | 30% / 0.193 | 60% / 0.240 | 60% / 0.195 |
| A bus at night | 9/52 | 40% / 0.158 | 50% / 0.181 | 60% / 0.195 |
| **Mean** | | **38.6% / 0.243** | **61.4% / 0.292** | **61.4% / 0.285** |

**The scene check did not improve mean P@10.** It helped two queries, hurt two
and tied three. Both hybrids returned 43 hits in 70 slots; scene-aware mAP was
slightly lower. The rainy-bus query was previously explored. On the six new
queries alone, both hybrids scored 60% mean P@10. This small experiment does
not establish a general advantage, so scene scoring remains opt-in.

Two limits show up in the individual results:

- For “a bus in the rain,” the snowy bus at rank 3 dropped out of the top 10.
  CLIP favored clear (0.452) over rain (0.331) and snow (0.217) for that image.
  Its replacement was rainy but had no bus label, leaving 7 correct results.
- For “a bus in the snow,” only 3 of the 18 matches reached the first 50.
  Both rerankers reached the highest possible P@10 for that pool: 30%.

[Exact prompts, confusion matrix, per-query scores and top-10 filenames](data/scene_results.json)

## Reproduce locally

Run from the repository root. Images, annotations, model weights and generated
indexes are not included in Git.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install torch torchvision transformers pillow numpy onnxruntime huggingface_hub
hf download openai/clip-vit-base-patch32 --local-dir model --include '*.json' merges.txt pytorch_model.bin
python3 yolo.py
```

The sample comes from [validation shard 000](https://huggingface.co/datasets/dronefreak/BDD100K/tree/876b2f5143fad994de9253480464d1cc115109d6/data/images_100k/100k/val/shard_000).
Obtain the shard under the dataset terms. Set `SHARD` to the directory containing
`metadata.jsonl` and its JPEGs. The following recreates the sample from the
5,000 annotation rows in their original order:

```bash
export SHARD="/path/to/shard_000"
python3 - <<'PY'
import json, os, random, shutil
from pathlib import Path

source = Path(os.environ["SHARD"])
with (source / "metadata.jsonl").open() as f:
    sample = random.Random(0).sample([json.loads(line) for line in f], 2000)
images = Path("data/images")
images.mkdir(parents=True, exist_ok=True)
for row in sample:
    shutil.copyfile(source / row["file_name"], images / row["file_name"])
Path("data/sample.json").write_text(json.dumps(sample))
PY
python3 search.py index   # CLIP embeddings
python3 yolo.py index     # all YOLO boxes, needed for hybrid search
```

## Next steps

**Associate riders with vehicles.** Today a person beside a parked bicycle can
pass the object check. A future rule could use the saved boxes to test whether
the person's box overlaps the upper part of a bicycle or motorcycle. BDD100K's
`rider` category includes both, while COCO calls the human a `person`. A
bicycle-specific query would still require a bicycle.

Only one of the 13 original queries tests riders. Its P@10 covers just ten
photos, so a one- or two-photo change would be weak evidence. Evaluate the
rule on more rider queries with labeled person–vehicle pairs before adopting it.

## Credits

Images and annotations: [BDD100K](https://www.bdd100k.com/), Fisher Yu et al.,
*BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*, CVPR 2020.
Models: [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
and [YOLOv10m ONNX](https://huggingface.co/onnx-community/yolov10m).
