# Research extension: calibration-aware abstention

## Relation to the original proposal
The original November proposal, *Query-Structured Counterfactual Verification for Label-Free Reasoning Segmentation*, asks how a frozen judge can choose the best of several candidate masks while preserving query context and using matched erase controls. Its fourth work-plan item explicitly lists abstention on gRefCOCO. Our completed experiment operationalizes that abstention direction: before trying to rank multiple masks, determine whether the first proposed mask should be emitted at all. The original QSCV ranking equation, eight-candidate study, anchor-aware controls, and type-aware ranking are not independently validated by the supplied pilot. Historical 50-query proposal numbers are not treated as verified final results.

## Related work and precise gap
- Liu, Ding & Jiang, GRES (CVPR 2023), https://arxiv.org/abs/2306.00968 — generalized referring segmentation includes no-target expressions and empty-mask evaluation.
- Liu et al., Seg-Zero (2025; revised 2026), https://arxiv.org/abs/2503.06520 — frozen reasoning-to-segmentation backbone used in the pilot.
- Li et al., Counterfactual Segmentation Reasoning (2025; revised April 2026), https://arxiv.org/abs/2506.21546 — HalluSegBench measures pixel-grounding hallucination and RobustSeg learns to abstain using counterfactual fine-tuning.
- Original proposal: privately included in the LMS submission.

No-target refusal, spatial hallucination and selective prediction are not novel in themselves. The specific research idea is to use **image-group deletion stability of a frozen overlay verifier's validation-calibrated operating point** as a low-compute three-action policy. Rather than always choosing mask/empty, flag masks that cross the decision boundary depending on which calibration image is removed. Evaluate whether this reduces harmful automatic foreground at comparable coverage. It is an exploratory contribution; the literature check is targeted rather than exhaustive and there is no priority or SOTA claim.

## Method (implemented)
Let M be the first candidate and s the judge's overlay yes-token score. For every validation image group g, fit t_g on all other validation images by maximizing balanced accuracy, breaking ties using the smallest maximizing threshold. If M is empty, return empty. Otherwise:
- RETURN EMPTY if s < min(t_g)
- RETURN MASK if s >= max(t_g)
- REVIEW otherwise, with no automatic mask.

This is a stability rule, not a posterior confidence interval, conformal guarantee or estimated human-review accuracy. It requires labelled calibration data but no trained parameters. The eight pilot folds yield seven thresholds at 0.0600904599 and one at 0.1824350506. Three cases disagree. The existing full-image and mask-keep policies are matched baselines, as are their jackknife variants.

## Confirmatory plan (not executed)
1. Restore the authorized ReasonSeg photos/annotations and run the original frozen Seg-Zero/SAM 2 and Qwen2.5-VL inference pipeline. Audit annotation consistency with an independent reviewer; adjudicate absence labels before predictions are opened. Report reviewer agreement and exclusion counts.
2. Use the prepared 238 validation queries and 277 fresh test queries (all inspected pilot-test image groups excluded). Confirm image-level split integrity, lock the manifest hashes, model versions, seeds, prompts and calibration algorithm.
3. Predefine all comparisons: raw Seg-Zero, full/keep/overlay binary, matched jackknife controls, plus a validation-only score-margin review control whose width is fixed to match jackknife validation coverage as closely as feasible. If margin control is added, implement and freeze it before opening fresh test scores. Compare an appropriate contemporary no-target method on the same authorized test images if feasible.
4. Report automatic coverage, conditional existence error, false emitted foreground fraction, null and real actions separately, real-only IoU among retained masks and whole-image-group success. For binary policies report mixed gIoU with the class prevalence. Do not impute review as correct empty. Report review load, stratify by query category including relations when present, and add group-bootstrap confidence intervals over fresh test images. A secondary calibration-group resampling sensitivity analysis should quantify threshold variation.
5. Hypothesis: at comparable automatic coverage, deletion disagreement reduces automatic false-mask emissions without excessive real-target loss. Do not claim support until held-out data are produced. Compare uncertainty bounds, report counterexamples and compute cost. If not supported, report the negative finding and inspect whether the score or threshold instability is the bottleneck.

Current evaluation: 18/21 coverage, 18/18 correct automatic existence decisions, 3 unresolved; six real masks auto retained. These are exploratory observations, not evidence of generalization. The larger experiment remains unrun.
