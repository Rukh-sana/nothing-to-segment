# ReasonSeg-Null pilot (preliminary): results

Val: 8 real + 14 impossible questions. Test: 8 real + 13 impossible. All choices fitted on val.

## 1. How often Seg-Zero draws a mask for an impossible question (test)

Overall: **100.0%**

| Kind | Mask drawn |
| --- | --- |
| borrowed | 100.0% |
| missing | 100.0% |
| property | 100.0% |

## 2. Detectors on test

N-acc = impossible questions rejected. T-acc = real questions kept. gIoU uses the gRefCOCO rule (an empty answer to an impossible question counts as 100).

| Method | Signals | AUROC [95% CI] | N-acc | T-acc | gIoU (all) | gIoU (real only) | N-acc borrowed | N-acc missing | N-acc property |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seg-Zero as is | - | n/a | 0.0 | 100.0 | 27.8 | 72.9 | 0.0 | 0.0 | 0.0 |
| Ask the judge directly | full | 0.990 [0.944, 1.000] | 100.0 | 75.0 | 83.4 | 56.3 | 100.0 | 100.0 | 100.0 |
| Combined detector (ours) | overlay0 | 1.000 [1.000, 1.000] | 92.3 | 100.0 | 84.9 | 72.9 | 100.0 | 66.7 | 100.0 |

## 3. Each signal alone (AUROC; 0.5 = no better than a coin)

| Signal | Direction | Val | Test | Test borrowed | Test missing | Test property |
| --- | --- | --- | --- | --- | --- | --- |
| overlay0 | higher = present | 0.991 | 1.000 | 1.000 | 1.000 | 1.000 |
| keep0 | higher = present | 0.991 | 0.990 | 1.000 | 0.958 | 1.000 |
| full | higher = present | 0.982 | 0.990 | 1.000 | 0.958 | 1.000 |
| think_neg | lower = present | 0.804 | 0.913 | 0.958 | 0.792 | 0.938 |
| erase_drop0 | higher = present | 0.679 | 0.798 | 0.812 | 0.708 | 0.844 |
| spatial0 | lower = present | 0.621 | 0.587 | 0.542 | 0.562 | 0.672 |
| erase_ctrl0 | higher = present | 0.607 | 0.808 | 0.854 | 0.708 | 0.812 |
| sam0 | lower = present | 0.589 | 0.529 | 0.635 | 0.396 | 0.469 |
| agree | higher = present | 0.500 | 0.510 | 0.458 | 0.542 | 0.562 |
