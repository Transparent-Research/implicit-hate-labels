# Experiment 1b: rater severity

Run metadata: `{"encoder": "answerdotai/ModernBERT-large", "width": 0, "min_raters": 3, "seconds": 667, "device": "cuda", "torch": "2.14.1+cu130", "gpu": "NVIDIA GB10", "cuda": "13.0"}`

Test comments with three or more raters, scored given each comment's actual raters; 5 seeds. beta is the learned weight on severity.

## unclear_is_no

| head | severity | text | β | NLL per vote ↓ | split AUC ↑ | spread ρ ↑ |
|---|---|---|---|---|---|---|
| soft | none | yes | +0.00 | 0.414 ± 0.008 | 0.763 ± 0.001 | 0.418 ± 0.005 |
| probit | none | yes | +0.00 | 0.409 ± 0.007 | 0.747 ± 0.004 | 0.391 ± 0.010 |
| soft | dataset | yes | -0.67 | 0.407 ± 0.007 | 0.765 ± 0.002 | 0.421 ± 0.004 |
| probit | dataset | yes | -0.46 | 0.399 ± 0.007 | 0.750 ± 0.004 | 0.397 ± 0.010 |
| soft | train_resid | yes | +8.02 | 0.402 ± 0.008 | 0.772 ± 0.003 | 0.434 ± 0.006 |
| probit | train_resid | yes | +6.55 | 0.402 ± 0.008 | 0.753 ± 0.004 | 0.403 ± 0.006 |
| soft | dataset | no | -0.44 | 0.573 ± 0.007 | 0.551 ± 0.010 | 0.044 ± 0.011 |
| soft | train_resid | no | +2.89 | 0.567 ± 0.008 | 0.559 ± 0.011 | 0.069 ± 0.009 |

## unclear_dropped

| head | severity | text | β | NLL per vote ↓ | split AUC ↑ | spread ρ ↑ |
|---|---|---|---|---|---|---|
| soft | none | yes | +0.00 | 0.396 ± 0.009 | 0.765 ± 0.003 | 0.417 ± 0.006 |
| probit | none | yes | +0.00 | 0.388 ± 0.007 | 0.746 ± 0.003 | 0.386 ± 0.005 |
| soft | dataset | yes | -0.69 | 0.388 ± 0.008 | 0.768 ± 0.003 | 0.422 ± 0.004 |
| probit | dataset | yes | -0.58 | 0.379 ± 0.007 | 0.750 ± 0.004 | 0.393 ± 0.006 |
| soft | train_resid | yes | +8.88 | 0.380 ± 0.008 | 0.777 ± 0.005 | 0.437 ± 0.008 |
| probit | train_resid | yes | +7.47 | 0.379 ± 0.008 | 0.753 ± 0.002 | 0.399 ± 0.005 |
| soft | dataset | no | -0.49 | 0.588 ± 0.007 | 0.536 ± 0.012 | 0.042 ± 0.012 |
| soft | train_resid | no | +3.53 | 0.581 ± 0.007 | 0.545 ± 0.016 | 0.069 ± 0.016 |
