# DatasetDoctor · AnnotRepair-Bench

DatasetDoctor is a vision-language agent that repairs object-detection annotations. AnnotRepair-Bench measures how well the agent can fix missing objects, duplicate or spurious boxes, incorrect labels, and misplaced boxes while preserving valid annotations.

2026 Fall course project for **Advanced Generative AI**, Sungkyunkwan University (2026-2학기 생성형인공지능특론).

## Benchmark

An episode contains one image, its initial annotations, and one injected error that can be repaired in a single edit. The agent sees the image with its current annotation overlay and can call `create_annotation`, `edit_annotation`, `delete_annotation`, `revert`, or `finish`. Each episode has a budget of 30 tool calls, including `finish`, and 500 seconds.

Episode Success requires matching classes and bounding-box IoU ≥ 0.75, zero remaining false positives and false negatives against the source-derived reference, valid trajectory replay, and a normal finish within budget. Annotation F1 before and after repair, preservation of initially correct objects, and operation-level diagnostics provide additional detail. See the [dataset card](docs/DATASET_CARD.md) and [scoring guide](docs/USAGE.md#채점).

## Course data

[Open the AnnotRepair-Bench site](https://annotrepair-bench.bsw8369.chatgpt.site).

[Download the released AnnotRepair public input bundle](https://drive.google.com/drive/folders/1yUAQsYwvGfaRrWsIUU7eho4blo2z3im5). Keep its directory structure when extracting the download into `data/AnnotRepair_public`:

```text
data/AnnotRepair_public/
├── benchmark.json
└── input/
    ├── episodes.json
    └── episode inputs and images
```

The course bundle contains 60 test episodes from 10 sources: DeepFruits, DFG Traffic Sign, Fruits, GWHD, KITTI, Open Images, Oxford-IIIT Pet, RDD2022, TACO, and VisDrone. The repository's collection configuration supports 12 sources for building other benchmarks. Source links, provenance and license information are in [collection.yaml](configs/collection.yaml) and the [dataset card](docs/DATASET_CARD.md). The linked bundle contains inference inputs. Scoring those inputs requires the corresponding course references. The generated fixture includes its own references and supports local scoring.

## Course result

| Model | Episode Success | Normal finishes |
| --- | ---: | ---: |
| Qwen3.5-4B | 13 / 60 (21.7%) | 60 / 60 |

The score is source-relative and describes the 60-episode course subset. Subset selection took episode outcomes into account, so the result is ineligible for official ranking.

## Run locally

Python 3.10 or later is required. The CPU fixture exercises the tools, runner and evaluator with scripted responses.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python scripts/smoke.py --dataset data/fixture --output runs/smoke
```

To use Qwen3.5-4B, install the [GPU dependencies](docs/USAGE.md#설치), prepare the model weights, then run inference with the downloaded public input bundle.

```bash
annotrepair prepare-model
annotrepair run --dataset data/AnnotRepair_public --output runs/public-example \
  --device cuda:0 --split test --limit 3 --no-evaluate
```

[Execution guide](docs/USAGE.md) · [Architecture](docs/ARCHITECTURE.md) · [Model backend](docs/MODELS.md) · [Replay dashboard](docs/DASHBOARD.md)
