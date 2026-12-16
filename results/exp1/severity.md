# Experiment 1b: rater severity

Run metadata: `{"encoder": "answerdotai/ModernBERT-large", "min_raters": 3, "seconds": 239, "device": "cuda", "torch": "2.14.1+cu130", "gpu": "NVIDIA GB10", "cuda": "13.0"}`

Test comments with three or more raters, scored given each comment's actual raters; 5 seeds. beta is the learned weight on severity.

## unclear_is_no

| head | severity | text | β | NLL per vote ↓ | split AUC ↑ | spread ρ ↑ |
|---|---|---|---|---|---|---|
| soft | none | yes | +0.00 | 0.406 ± 0.007 | 0.778 ± 0.004 | 0.444 ± 0.011 |
| probit | none | yes | +0.00 | 0.398 ± 0.007 | 0.771 ± 0.006 | 0.433 ± 0.013 |
| soft | dataset | yes | -0.66 | 0.397 ± 0.007 | 0.781 ± 0.004 | 0.449 ± 0.009 |
| probit | dataset | yes | -0.51 | 0.388 ± 0.006 | 0.775 ± 0.004 | 0.440 ± 0.010 |
| soft | train_resid | yes | +4.75 | 0.388 ± 0.008 | 0.786 ± 0.005 | 0.458 ± 0.013 |
| probit | train_resid | yes | +3.98 | 0.379 ± 0.006 | 0.779 ± 0.008 | 0.447 ± 0.018 |
| soft | dataset | no | -0.44 | 0.573 ± 0.007 | 0.551 ± 0.010 | 0.044 ± 0.011 |
| soft | train_resid | no | +2.89 | 0.567 ± 0.008 | 0.559 ± 0.011 | 0.069 ± 0.009 |

## unclear_dropped

| head | severity | text | β | NLL per vote ↓ | split AUC ↑ | spread ρ ↑ |
|---|---|---|---|---|---|---|
| soft | none | yes | +0.00 | 0.388 ± 0.011 | 0.780 ± 0.005 | 0.441 ± 0.006 |
| probit | none | yes | +0.00 | 0.377 ± 0.007 | 0.775 ± 0.004 | 0.435 ± 0.005 |
| soft | dataset | yes | -0.76 | 0.380 ± 0.011 | 0.783 ± 0.005 | 0.446 ± 0.007 |
| probit | dataset | yes | -0.61 | 0.366 ± 0.007 | 0.779 ± 0.004 | 0.441 ± 0.004 |
| soft | train_resid | yes | +5.48 | 0.366 ± 0.010 | 0.791 ± 0.005 | 0.460 ± 0.009 |
| probit | train_resid | yes | +3.96 | 0.353 ± 0.008 | 0.787 ± 0.004 | 0.454 ± 0.008 |
| soft | dataset | no | -0.49 | 0.588 ± 0.007 | 0.536 ± 0.012 | 0.042 ± 0.012 |
| soft | train_resid | no | +3.53 | 0.581 ± 0.007 | 0.545 ± 0.016 | 0.069 ± 0.016 |
