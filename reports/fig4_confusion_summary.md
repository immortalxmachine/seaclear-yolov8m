# Fig 4 - confusion summary (Stage 2)

> All numbers are **validation estimates**: the 1,722-image val set was also used for checkpoint selection and there is no held-out test set.

| group | fp_share | missed_rate |
|---|---|---|
| plastic | 0.2680 | 0.0674 |
| metal | 0.0560 | 0.0400 |
| foam | 0.0400 | 0.0664 |
| other | 0.6360 | 0.0786 |

Paper FP shares: other 0.68, plastic 0.24.

Inter-group confusions >= 1% of the true column (pred, true, fraction):


