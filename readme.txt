# Nothing to Segment
## Calibration-aware abstention for reasoning segmentation

Computer vision semester project · exploratory pilot and reproducible evaluation.

**Status:** completed exploratory Seg-Zero pilot with 43 cached scored queries (22 validation, 21 test) on 16 disjoint image groups, plus a CPU-only extension on those same predictions. No fresh model inference is needed for reproduction. **The pilot is small and previously inspected; the extension is exploratory.**

**Technical documentation:** [reproducibility and limitations](docs/ENGINEERING_AUDIT.md) · [research extension](docs/RESEARCH_EXTENSION.md). The final slides, original proposal, executed notebook outputs and results video are in the private LMS package.

## Research question and contribution

Can a frozen reasoning segmenter suppress masks for requests whose targets are absent while preserving valid predictions? A second question is whether sensitivity to the calibration images identifies cases that should be sent for review.

Our scoped contributions are (1) a reviewed absent-target query manifest paired with ReasonSeg images, (2) a frozen mask-overlay verification gate for Seg-Zero/SAM 2, and (3) an image-group jackknife triage audit, which marks calibration disagreement as *review* rather than forcing an empty/nonempty response. These are incremental research contributions; no first-ever or state-of-the-art claim is made. The original proposal studied candidate ranking via QSCV; abstention was an explicit part of its work plan. We narrowed the empirical scope to the abstention direction. The QSCV code is retained for provenance, but its complete multi-candidate ranking equation and historical 50-query results were not independently validated by the supplied final pilot. The verifier requires labelled validation queries for threshold calibration; no model-weight updates occur.

## Reproduce on CPU

Python 3.10+ (tested with Python 3.12). Extract the **whole archive**. Open a terminal at its root.

```bash
python -m venv .venv
```

Windows PowerShell: `.\.venv\Scripts\Activate.ps1` (if blocked, use `.venv\Scripts\python.exe` instead of `python`). Linux/macOS: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements-cpu.txt
python reproduce_pilot.py
```

The command audits annotation bookkeeping, verifies score IDs and raw saved candidate mask areas, recomputes the binary-gate results, runs the image-group jackknife triage, plots results, and runs the CPU unit tests. No GPU, photographs or model weights are needed for cached evaluation. Nine audited unit tests are run; exact tested dependency versions are listed in requirements-cpu-tested.txt.  Internet may be required to install dependencies. The standalone extension can be run as `python scripts/calibration_triage.py`. For Colab, open `notebooks/CPU_Reproduce.ipynb`, set hardware accelerator to None and upload this complete ZIP. The Python workflow was tested locally; the convenience Colab upload notebook has not been executed on Colab.

## Experimental design

* Dataset: source ReasonSeg with absent-target queries generated and reviewed. Of 696 proposed null queries, 320 were explicitly accepted, 216 explicitly dropped and 160 undecided (excluded). Available manifest: 216 real and 320 null queries (536 total), **not** 536 completed model predictions. Split: 238 validation, 298 test. The supplied decisions have not been independently re-annotated.
* Completed pilot: 8 validation image groups (8 real + 14 null queries) and 8 disjoint test image groups (8 real + 13 null queries: 6 borrowed, 3 missing, 4 property; no relation queries). Two Seg-Zero candidate masks per query, first mask evaluated.
* Frozen Seg-Zero/SAM 2 generates masks. The frozen Qwen2.5-VL judge evaluates the entire image (full), the red candidate overlay (overlay), and image retaining the candidate (keep). Model score is an estimated yes-token score, not a calibrated probability. Sample directions are fixed for these three positive signals.
* Binary gate: reject if mask is empty or score is below a threshold selected to maximize balanced accuracy on validation, with the smallest maximizing threshold breaking ties. No test labels fit the threshold.
* **Jackknife triage:** repeat this calibration eight times, each time omitting one whole validation image group. Given a nonempty candidate, return the mask only if all eight thresholds accept it; return empty if none accept; otherwise route for review. An already empty candidate remains empty. The range is 0.06009046 to 0.18243505. Review is unresolved, not a correct rejection and not simulated human performance.

## Results on the cached pilot

| Binary method | Null rejected (13) | Real retained (8) | Mixed gIoU | Real-only IoU |
|---|---:|---:|---:|---:|
| Original Seg-Zero | 0/13 | 8/8 | 27.8% | 72.9% |
| Full-image judge | 13/13 | 6/8 | 83.4% | 56.3% |
| Mask-overlay gate | 12/13 | 8/8 | 84.9% | 72.9% |
| Mask-keep gate | 13/13 | 7/8 | 85.0% | 60.7% |

The overlay gate retains all real masks and reduces mean automatically emitted foreground on absent queries from **17.51% to 0.72% of image pixels** (per-query mean, normalized by image area). The single overlay threshold is 0.06009046. It misses one missing-target request. Mask-keep has a slightly higher mixed gIoU but incorrectly rejects a real target.

### New analysis: calibration-aware three-action gate

| Actual target | Automatic empty | Automatic mask | Review |
|---|---:|---:|---:|
| Absent (13) | 12 | 0 | 1 |
| Present (8) | 0 | 6 | 2 |

18/21 decisions are automatic (85.7% coverage), and 18/18 automatic existence decisions match the supplied labels. Three cases require review. Identical jackknife controls on full-image and mask-keep scores defer no test cases and still make two and one false real rejections, respectively. See the full triage report. This is **conditional accuracy**, not 100% accuracy on all queries, and not 100% pixel IoU. The gate emits zero automatic false-mask pixels on the 13 nulls but one null case is unresolved. This trades coverage for reliability, retaining six real masks automatically rather than eight. Among those six, saved mean mask IoU is 73.7%; even correct existence decisions do not guarantee correct segmentation. The single overlay gate gets every query's existence decision right on 7/8 image groups, including real IoU >= 0.5 on 6/8 groups. The triage gate resolves all queries correctly on 6/8 groups, including mask IoU >= 0.5 on 5/8 groups; it defers cases on two groups.

![Threshold sensitivity](audited_results/triage/triage_band.png)

![Normalized foreground area](audited_results/triage/hallucinated_area.png)

See [binary results](audited_results/pilot/results.md), [binary metrics](audited_results/pilot/metrics.json), [per-query predictions](audited_results/pilot/predictions.csv), [CPU run log](audited_results/reproduction.log), [paired mask illustration](audited_results/figures/qualitative-proof.png), [triage report](audited_results/triage/results.md), [all triage decisions](audited_results/triage/decisions.csv), [Colab pilot source](notebooks/completed_pilot.ipynb), and [Kaggle pilot source](notebooks/completed_kaggle_pilot.ipynb). The private LMS archive preserves the executed originals and raw Seg-Zero overlays; this public-ready bundle strips notebook outputs.

### Metric definitions and caveats

* Null rejection = correct empty responses / null queries. Real retention = nonempty responses / real queries. Retention is about existence, not mask quality.
* Mixed gIoU = mean real-query mask intersection / union, assigning one to correct empty null decisions and zero to erroneous nonempty null predictions. Incorrect rejections of real queries score zero. We do not assign gIoU to unresolved triage outcomes.
* Mean emitted foreground = mean (emitted mask pixels / image pixels) across null queries. Review does not emit a mask, but remains unresolved. This is a spatial burden measure, not a percentage of all pixels summed across images.
* Accuracy among automatically decided cases uses a separate denominator from coverage. An abstaining/review policy must report both.
* Image-group bootstrap for the original binary results respects within-image dependence; fixed thresholds and just eight test groups limit inference. A perfect sample AUROC is not proof of generalisation.
* Saved candidate arrays independently verify candidate mask area and null masks. Saved positive intersection/union arithmetic is verified, but the ground truth photos and masks are not bundled, so positive pixel IoUs cannot be independently recomputed here.
* The latest score-only ZIP and full archive have identical query IDs, candidate areas and principal scores. Two test records differ only in anchor/geometry-related auxiliary scores. This package uses the latest scores. The privately retained completed Colab and Kaggle notebooks record actual GPU execution; their source-only copies are supplied here. CPU replay is not new inference.

## Literature and independent confirmation

No-target segmentation and hallucination are established research topics. GRES (CVPR 2023) includes no-target expressions and gIoU. Seg-Zero (2025) supplies the reasoning segmenter. Counterfactual Segmentation Reasoning (2025 preprint) introduces HalluSegBench and counterfactual fine-tuning. Our contribution is a low-compute, post-hoc calibration stability and spatial burden audit on a paired reasoning-segmentation pilot, rather than a claim to invent abstention.

- Liu, Ding & Jiang (CVPR 2023), *GRES: Generalized Referring Expression Segmentation*: https://arxiv.org/abs/2306.00968
- Liu et al. (2025), *Seg-Zero: Reasoning-Chain Guided Segmentation via Cognitive Reinforcement*: https://arxiv.org/abs/2503.06520
- Li et al. (2025), *Counterfactual Segmentation Reasoning: Diagnosing and Mitigating Pixel-Grounding Hallucination*: https://arxiv.org/abs/2506.21546

**Future confirmation (not executed):** `notebooks/continue_confirmation.ipynb` prepares a larger experiment (238 validation and 277 fresh test queries, excluding all previously inspected pilot-test image groups). It requires the source images/masks, GPU and model access. Inference dependency compatibility remains unverified here. Before future evaluation, fix the binary and triage policies and the coverage/quality criteria; evaluate the jackknife with new cached validation/test predictions as a separate confirmatory analysis. A larger untouched test and second independent annotation review are needed for a publishable empirical claim.

## Repository contents

- `reproduce_pilot.py`, `requirements-cpu.txt`: one-command reproducibility.
- `qscv/`, `nts/`, `scripts/`, `tests/`: full implementation, original experiments, stricter auditing, new triage test.
- `work/pilot/`: 43 cached scores, manifests, and raw mask candidates.
- `work/manifests/`, `work/null/`: source query manifest and review decisions.
- `work/confirmation/`: saved holdout protocol and cached validation records.
- `notebooks/`: source-only notebooks and optional confirmation workflow.
- `audited_results/`: verified metrics, CSV decisions, figures and execution logs.
- `docs/REPOSITORY_SETUP.md`: repository maintenance and redistribution guidance.

Project repository: https://github.com/Rukh-sana/nothing-to-segment-Image-Segmentation-. The full private LMS submission includes the presentation, proof video, and original executed notebooks.

This archive is self-contained for CPU reproduction. For public distribution, verify upstream ReasonSeg/model licences and permissions for derived masks, annotated queries and source imagery. The original ground-truth image dataset, original photo overlays, model weights, presentation and video are not included in this public-ready bundle. Confirm redistribution rights for queries, derived masks and scores before publishing; if rights are uncertain, keep them private and share the LMS archive with the assessor. Do not upload private data, model tokens or credentials.

## Contributions and transparency

AI-assisted support was used for repository organization, documentation, code review, CPU reproducibility tooling and development of the exploratory jackknife analysis. The saved experimental predictions originate from the supplied executed pilot notebooks and score files. No new GPU inference is claimed. Refer to the course requirements for the formal AI-use declaration, if required.
