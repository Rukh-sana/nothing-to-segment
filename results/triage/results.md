# Image-group jackknife triage

Calibration: 22 queries from 8 images. Test: 21 queries from 8 images.
Fold thresholds range from 0.06009046 to 0.18243505.

| Method | Null empty / mask / review | Real mask / empty / review | Auto coverage | Auto decision accuracy | Mean null emitted foreground |
|---|---|---|---:|---:|---:|
| Seg-Zero | 0 / 13 / 0 | 8 / 0 / 0 | 100.0% | 38.1% | 17.51% |
| Full image | 13 / 0 / 0 | 6 / 2 / 0 | 100.0% | 90.5% | 0.00% |
| Mask keep | 13 / 0 / 0 | 7 / 1 / 0 | 100.0% | 95.2% | 0.00% |
| Single overlay | 12 / 1 / 0 | 8 / 0 / 0 | 100.0% | 95.2% | 0.72% |
| Full-image triage | 13 / 0 / 0 | 6 / 2 / 0 | 100.0% | 90.5% | 0.00% |
| Mask-keep triage | 13 / 0 / 0 | 7 / 1 / 0 | 100.0% | 95.2% | 0.00% |
| Jackknife triage | 12 / 0 / 1 | 6 / 0 / 2 | 85.7% | 100.0% | 0.00% |

The identical jackknife rule is also applied to full-image and mask-keep scores as matched controls. Neither defers a test case in this pilot; their original false real rejections remain.

Mean null emitted foreground = mean fraction of image pixels sent as a mask on absent queries, over all null queries (including review as no automatic mask). This is different from gIoU. Review cases remain unresolved. Do not compare triage gIoU to binary gates as if review were a correct empty output.
A mask decision can still have low pixel IoU. Full-pair success requires correct automatic action on every query for that image; quality-aware success additionally requires saved IoU >= 0.5 for the real query.
The thresholds are fit by balanced accuracy on the remaining calibration image groups, using the smallest threshold in ties. The gate has no new learned model parameters, but requires labeled calibration.
This audit is post hoc on an already inspected pilot. Confirmation requires an untouched image-level test set. No statistical superiority is claimed.
