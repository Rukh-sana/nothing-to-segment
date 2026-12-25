# Synthetic smoke test: results

Val: 60 real + 140 impossible questions. Test: 60 real + 140 impossible. All choices fitted on val.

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
| Seg-Zero as is | - | n/a | 0.0 | 100.0 | 13.9 | 46.3 | 0.0 | 0.0 | 0.0 |
| Ask the judge directly | full | 0.863 [0.811, 0.911] | 75.0 | 100.0 | 66.4 | 46.3 | 75.0 | 100.0 | 0.0 |
| Combined detector (ours) | keep0, overlay0, agree, full | 0.922 [0.882, 0.953] | 76.4 | 93.3 | 66.8 | 44.3 | 71.7 | 100.0 | 20.0 |

## 3. Each signal alone (AUROC; 0.5 = no better than a coin)

| Signal | Direction | Val | Test | Test borrowed | Test missing | Test property |
| --- | --- | --- | --- | --- | --- | --- |
| keep0 | higher = present | 0.889 | 0.864 | 0.881 | 1.000 | 0.401 |
| full | higher = present | 0.888 | 0.863 | 0.881 | 1.000 | 0.400 |
| overlay0 | higher = present | 0.869 | 0.869 | 0.838 | 0.950 | 0.717 |
| erase_drop0 | higher = present | 0.854 | 0.838 | 0.851 | 0.950 | 0.467 |
| erase_ctrl0 | higher = present | 0.838 | 0.836 | 0.844 | 0.950 | 0.467 |
| agree | lower = present | 0.546 | 0.547 | 0.500 | 0.500 | 0.831 |
| spatial0 | lower = present | 0.518 | 0.502 | 0.506 | 0.500 | 0.500 |
| sam0 | lower = present | 0.506 | 0.493 | 0.500 | 0.500 | 0.451 |
