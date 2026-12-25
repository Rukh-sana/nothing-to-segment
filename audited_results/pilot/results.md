# Exploratory pilot (cached predictions)

Validation: {'real': 8, 'borrowed': 7, 'property': 5, 'missing': 2}. Test: {'real': 8, 'borrowed': 6, 'missing': 3, 'property': 4}, 8 image groups.

Overlay is the primary method; full and keep are judge baselines. Fixed mean is secondary, not a claimed superior method. All thresholds maximize validation balanced accuracy. Empty masks remain empty.

| Method | AUROC | N-acc (%) | T-acc (%) | gIoU all (%) | Real IoU (%) | Correct nulls | Incorrect real rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| segzero | — | 0.0 | 100.0 | 27.8 | 72.9 | 0/13 | 0/8 |
| full | 0.990 | 100.0 | 75.0 | 83.4 | 56.3 | 13/13 | 2/8 |
| overlay | 1.000 | 92.3 | 100.0 | 84.9 | 72.9 | 12/13 | 0/8 |
| keep | 0.990 | 100.0 | 87.5 | 85.0 | 60.7 | 13/13 | 1/8 |
| sam | 0.471 | 46.2 | 50.0 | 46.3 | 46.5 | 6/13 | 4/8 |
| agreement | 0.510 | 92.3 | 0.0 | 57.1 | 0.0 | 12/13 | 8/8 |
| reasoning_negation | 0.913 | 61.5 | 100.0 | 65.8 | 72.9 | 8/13 | 0/8 |
| mask_area | 0.356 | 15.4 | 87.5 | 33.8 | 63.6 | 2/13 | 1/8 |
| query_length | 0.558 | 76.9 | 50.0 | 63.0 | 40.4 | 10/13 | 4/8 |
| full_overlay_mean | 0.990 | 100.0 | 75.0 | 83.4 | 56.3 | 13/13 | 2/8 |

Image-group bootstrap intervals in metrics.json are conditional on the sampled groups and fixed validation thresholds. A degenerate interval on an all-success tiny sample is not proof of certainty. Query length is a crude text-only confounding check, not a vision baseline. Test class prevalence affects mixed gIoU. Original photographs and masks are required to independently check the saved positive IoUs.
