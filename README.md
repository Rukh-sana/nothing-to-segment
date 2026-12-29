# Nothing to Segment
### Calibration-aware abstention for reasoning segmentation

A computer vision semester project investigating when a reasoning segmentation model should **return a mask, return an empty mask, or defer an uncertain prediction for review**.

The framework combines frozen Seg-Zero, SAM 2 and Qwen2.5-VL models with a validation-calibrated semantic verification gate. The completed experiment is an exploratory pilot; the larger confirmation study is prepared but not yet executed.

[**Results**](#results) · [**Reproduce the pilot**](#reproduce-on-cpu) · [**Method**](#method) · [**Dataset**](#dataset) · [**Research extension**](docs/RESEARCH_EXTENSION.md) · [**Detailed instructions**](readme.txt)

## Problem and contribution

A reasoning segmenter may generate a plausible foreground mask even when no object satisfies the query. We assess a lightweight, training-free decision layer that checks candidate–query consistency before emitting foreground.

- **Paired benchmark:** present- and absent-target queries associated with ReasonSeg images.
- **Semantic verification:** compare three image representations (full image, red mask overlay and foreground retained with blurred background).
- **Calibration-aware triage:** estimate how sensitive the operating threshold is to the validation images and defer disagreements rather than force a prediction.

The model weights remain frozen; the decision thresholds require labelled validation queries. No first-ever or state-of-the-art claim is made.

## Results

**Completed pilot:** 22 validation queries and 21 held-out test queries, from eight disjoint image groups per split. All results below are based on cached inference outputs.

### Binary segmentation decisions

| Method | Absent queries rejected (13) | Present masks retained (8) | Mixed gIoU | Real-only IoU |
|---|---:|---:|---:|---:|
| Raw Seg-Zero | 0/13 | 8/8 | 27.8% | 72.9% |
| Full-image verifier | 13/13 | 6/8 | 83.4% | 56.3% |
| **Mask-overlay verifier** | **12/13** | **8/8** | **84.9%** | **72.9%** |
| Mask-keep verifier | 13/13 | 7/8 | 85.0% | 60.7% |

![Absence rejection, valid-mask retention and mixed gIoU on the held-out pilot](results/figures/pilot_performance.png)

The overlay gate was selected because it retained all eight real candidates while rejecting 12 of 13 null requests. Mean emitted foreground on absent queries decreased from **17.51% to 0.72%** of image area. It does not refine pixel boundaries; the real-only IoU is unchanged. The mask-keep gate has slightly higher mixed gIoU but rejects one real target.

### Three-action calibration-aware policy

| Ground truth | Return empty | Return mask | Review |
|---|---:|---:|---:|
| Absent (13) | 12 | 0 | 1 |
| Present (8) | 0 | 6 | 2 |

**18/21 automatic decisions (85.7% coverage); 18/18 correct automatic existence decisions; 3 unresolved reviews.** This is conditional existence accuracy, not 100% overall accuracy or perfect segmentation. No false automatic mask was emitted for the 13 nulls, but one null was deferred. The six retained real masks have saved mean IoU of 73.7%.

![Calibration threshold sensitivity and the review region](results/triage/triage_band.png)

![Mean foreground emitted on absent-target queries](results/triage/hallucinated_area.png)

### Inspect the evidence

| Artifact | Link |
|---|---|
| Binary evaluation report | [Report](results/pilot/results.md) · [Metrics JSON](results/pilot/metrics.json) · [Per-query predictions CSV](results/pilot/predictions.csv) |
| Three-action evaluation | [Report](results/triage/results.md) · [Metrics JSON](results/triage/metrics.json) · [Decisions CSV](results/triage/decisions.csv) |
| Visual results | [Performance comparison](results/figures/pilot_performance.png) · [Paired mask illustration](results/figures/qualitative-proof.png) · [Threshold sensitivity](results/triage/triage_band.png) · [Foreground area](results/triage/hallucinated_area.png) |
| Benchmark bookkeeping | [Summary](results/benchmark_audit.md) · [JSON](results/benchmark_audit.json) |
| Reproducibility | [CPU run log](results/reproduction.log) · [Test results](results/tests.txt) · [Engineering notes](docs/ENGINEERING_AUDIT.md) |
| Notebook source | [Colab pilot](notebooks/completed_pilot.ipynb) · [Kaggle pilot](notebooks/completed_kaggle_pilot.ipynb) · [CPU replay](notebooks/CPU_Reproduce.ipynb) |

![Paired candidate-mask illustration from the saved pilot](results/figures/qualitative-proof.png)

The public notebook copies contain source cells without their original execution outputs. The original executed notebooks, photograph overlays, presentation and proof video are retained in the private LMS submission.

## Method

```mermaid
flowchart TD
    A["Image + natural-language query"] --> B["Seg-Zero: reasoning, box and points"]
    B --> C["SAM 2: candidate segmentation mask"]
    C --> D["Qwen2.5-VL: full / overlay / keep verification"]
    D --> E["Validation-calibrated overlay score"]
    E --> F["Image-group jackknife thresholds"]
    F --> G["Return empty"]
    F --> H["Return mask"]
    F --> I["Review"]
```

The verifier computes a normalized yes-versus-no token score. It is not a calibrated probability of correctness. The binary gate rejects an empty candidate or a nonempty candidate with score below the validation threshold (0.06009046 for overlay). The threshold maximizes balanced accuracy on validation, with the smallest maximizing threshold used for ties.

For the jackknife analysis, remove one validation image group at a time and refit the threshold. Eight folds yield thresholds ranging from 0.06009046 to 0.18243505. For a nonempty candidate:

- Score below every threshold: return empty.
- Score at or above every threshold: return the mask.
- Otherwise: defer to review.

Review is an unresolved prediction, not a correct rejection. Two candidates were generated per pilot query; the first candidate is evaluated consistently across methods. The original multi-candidate QSCV ranking work is retained as historical implementation, not a validated empirical claim.

## Dataset

| Split | Present | Absent | Total |
|---|---:|---:|---:|
| Prepared validation | 93 | 145 | 238 |
| Prepared test | 123 | 175 | 298 |
| **Prepared benchmark** | **216** | **320** | **536** |
| Completed pilot validation | 8 | 14 | 22 |
| Completed pilot test | 8 | 13 | 21 |
| **Completed pilot** | **16** | **27** | **43** |

Of 696 proposed absent queries, 320 were accepted, 216 dropped and 160 left undecided/excluded. Null-query types are borrowed, missing, property and relation; the pilot test contains six borrowed, three missing and four property queries, with no relation examples. Annotation decisions have not been independently re-annotated.

The repository contains cached scores, review decisions, manifests and derived candidate masks for CPU replay. Original ReasonSeg photographs and ground-truth masks are not included.

## Reproduce on CPU

Clone or download the **complete repository**, then open a terminal at its root. Python 3.10+ is recommended (tested with Python 3.12).

```bash
git clone https://github.com/Rukh-sana/nothing-to-segment.git
cd nothing-to-segment
python -m venv .venv
```

Activate the virtual environment:

- Windows PowerShell: `.\.venv\Scripts\Activate.ps1` (or run `.venv\Scripts\python.exe` directly).
- macOS/Linux: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements-cpu.txt
python reproduce_pilot.py
```

The replay checks benchmark bookkeeping, cached candidate IDs and mask areas, regenerates binary and triage evaluation reports and figures in `results/`, and runs nine evaluation/triage unit tests. No GPU, source photographs or model weights are required for cached replay. For exact tested versions see [requirements-cpu-tested.txt](requirements-cpu-tested.txt). Install dependencies with network access if needed.

For a standalone triage analysis:

```bash
python scripts/calibration_triage.py
```

The optional [CPU Colab notebook](notebooks/CPU_Reproduce.ipynb) is a convenience wrapper; its upload workflow has not been tested on Colab. The GPU notebook source is provided separately. Fresh inference requires the original images, model access and compatible GPU dependencies.

## Repository structure

| Path | Contents |
|---|---|
| [`qscv/`](qscv/) | Candidate generation, view construction, semantic verification and scoring |
| [`nts/`](nts/) | Absent-query and dataset preparation |
| [`scripts/`](scripts/) | Experiments, threshold calibration, plotting and confirmation preparation |
| [`tests/`](tests/) | Evaluation and triage unit tests, plus legacy tests |
| [`work/pilot/`](work/pilot/) | 43 cached scored queries and saved candidate masks |
| [`work/manifests/`](work/manifests/) · [`work/null/`](work/null/) | Prepared benchmark and review decisions |
| [`work/confirmation/`](work/confirmation/) | Prepared independent confirmation protocol |
| [`notebooks/`](notebooks/) | CPU replay and source-only GPU notebooks |
| [`results/`](results/) | Reports, metrics, predictions, figures and execution logs |
| [`docs/`](docs/) | Technical documentation, limitations and maintenance guidance |

## Limitations and next steps

- The completed pilot is small and previously inspected. The triage extension is exploratory, not an independent confirmation.
- Mixed gIoU averages real mask IoUs and assigns 1 to correct empty null decisions and 0 to false nonempty null decisions. Incorrect real rejections score 0. Review is not assigned a binary gIoU.
- Candidate areas and saved intersection/union arithmetic can be verified; fresh positive pixel-overlap checks require the original ground truth.
- The score is a normalized semantic verifier signal, not a posterior probability, and the jackknife range is not a statistical confidence interval.
- The prepared [confirmation experiment](notebooks/continue_confirmation.ipynb), consisting of 238 validation and 277 fresh test queries with inspected pilot-test groups excluded, has not been run. A larger independent evaluation, independent annotation review and comparable uncertainty baselines are required before making publication-level claims.

See [research extension](docs/RESEARCH_EXTENSION.md) and [engineering notes](docs/ENGINEERING_AUDIT.md) for details. Check dataset/model redistribution permissions; do not distribute private files, model tokens or credentials. See [detailed submission instructions and transparency note](readme.txt).

## Related work

- Lai et al., *LISA: Reasoning Segmentation via Large Language Model* (CVPR 2024), [paper](https://arxiv.org/abs/2308.00692).
- Liu, Ding & Jiang, *GRES: Generalized Referring Expression Segmentation* (CVPR 2023), [paper](https://arxiv.org/abs/2306.00968).
- Liu et al., *Seg-Zero: Reasoning-Chain Guided Segmentation via Cognitive Reinforcement* (2025), [paper](https://arxiv.org/abs/2503.06520).
- Li et al., *Counterfactual Segmentation Reasoning: Diagnosing and Mitigating Pixel-Grounding Hallucination* (2025 preprint), [paper](https://arxiv.org/abs/2506.21546).

The research contribution is a frozen, mask-conditioned verification gate with image-group calibration-disagreement-based review, not the invention of no-target segmentation or selective prediction.
