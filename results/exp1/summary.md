# Experiment 1 results

Run metadata: `{"encoder": "answerdotai/ModernBERT-large", "pooling": "masked mean, frozen", "min_raters": 3, "split": "70/10/20 by comment_id", "seconds": 90, "device": "cuda", "torch": "2.14.1+cu130", "gpu": "NVIDIA GB10", "cuda": "13.0"}`

## unclear_is_no

Test comments with three or more raters; 5 seeds.
Lowest NLL by seed: {'betabin': 5}.

| scope | head | n | NLL per vote ↓ | ECE ↓ | split AUC ↑ | spread ρ ↑ |
|---|---|---|---|---|---|---|
| all | majority | 3449 | 0.412 ± 0.010 | 0.022 ± 0.008 | 0.773 ± 0.004 | 0.436 ± 0.011 |
| all | soft | 3449 | 0.407 ± 0.008 | 0.018 ± 0.007 | 0.776 ± 0.004 | 0.439 ± 0.008 |
| all | betabin | 3449 | 0.394 ± 0.006 | 0.018 ± 0.007 | 0.778 ± 0.004 | 0.445 ± 0.008 |
| all | probit | 3449 | 0.400 ± 0.007 | 0.020 ± 0.004 | 0.770 ± 0.007 | 0.432 ± 0.016 |

By focus group (comments most raters tagged):

| scope | head | n | NLL per vote ↓ | split AUC ↑ | spread ρ ↑ |
|---|---|---|---|---|---|
| anti-Black | majority | 429 | 0.433 ± 0.019 | 0.708 ± 0.008 | 0.321 ± 0.028 |
| antisemitic | majority | 118 | 0.528 ± 0.032 | 0.723 ± 0.033 | 0.339 ± 0.063 |
| anti-Asian | majority | 95 | 0.324 ± 0.025 | 0.779 ± 0.014 | 0.383 ± 0.056 |
| anti-gay | majority | 491 | 0.382 ± 0.015 | 0.748 ± 0.016 | 0.385 ± 0.027 |
| anti-Black | soft | 429 | 0.434 ± 0.025 | 0.706 ± 0.008 | 0.318 ± 0.016 |
| antisemitic | soft | 118 | 0.518 ± 0.040 | 0.732 ± 0.033 | 0.359 ± 0.077 |
| anti-Asian | soft | 95 | 0.325 ± 0.026 | 0.768 ± 0.020 | 0.372 ± 0.054 |
| anti-gay | soft | 491 | 0.383 ± 0.005 | 0.744 ± 0.018 | 0.381 ± 0.026 |
| anti-Black | betabin | 429 | 0.407 ± 0.012 | 0.707 ± 0.011 | 0.325 ± 0.027 |
| antisemitic | betabin | 118 | 0.513 ± 0.036 | 0.732 ± 0.042 | 0.355 ± 0.071 |
| anti-Asian | betabin | 95 | 0.298 ± 0.024 | 0.769 ± 0.045 | 0.380 ± 0.084 |
| anti-gay | betabin | 491 | 0.363 ± 0.010 | 0.744 ± 0.024 | 0.382 ± 0.040 |
| anti-Black | probit | 429 | 0.410 ± 0.008 | 0.705 ± 0.019 | 0.323 ± 0.047 |
| antisemitic | probit | 118 | 0.514 ± 0.040 | 0.745 ± 0.048 | 0.382 ± 0.096 |
| anti-Asian | probit | 95 | 0.305 ± 0.021 | 0.766 ± 0.028 | 0.376 ± 0.067 |
| anti-gay | probit | 491 | 0.371 ± 0.015 | 0.726 ± 0.021 | 0.353 ± 0.036 |

## unclear_dropped

Test comments with three or more raters; 5 seeds.
Lowest NLL by seed: {'betabin': 5}.

| scope | head | n | NLL per vote ↓ | ECE ↓ | split AUC ↑ | spread ρ ↑ |
|---|---|---|---|---|---|---|
| all | majority | 2965 | 0.390 ± 0.008 | 0.019 ± 0.004 | 0.780 ± 0.005 | 0.442 ± 0.011 |
| all | soft | 2965 | 0.387 ± 0.008 | 0.018 ± 0.006 | 0.779 ± 0.003 | 0.441 ± 0.005 |
| all | betabin | 2965 | 0.375 ± 0.007 | 0.025 ± 0.004 | 0.781 ± 0.004 | 0.444 ± 0.005 |
| all | probit | 2965 | 0.378 ± 0.009 | 0.023 ± 0.007 | 0.773 ± 0.002 | 0.432 ± 0.007 |

By focus group (comments most raters tagged):

| scope | head | n | NLL per vote ↓ | split AUC ↑ | spread ρ ↑ |
|---|---|---|---|---|---|
| anti-Black | majority | 368 | 0.386 ± 0.013 | 0.700 ± 0.014 | 0.282 ± 0.025 |
| antisemitic | majority | 101 | 0.513 ± 0.037 | 0.709 ± 0.052 | 0.340 ± 0.091 |
| anti-Asian | majority | 83 | 0.293 ± 0.037 | 0.770 ± 0.023 | 0.344 ± 0.055 |
| anti-gay | majority | 432 | 0.352 ± 0.021 | 0.751 ± 0.023 | 0.375 ± 0.044 |
| anti-Black | soft | 368 | 0.384 ± 0.018 | 0.700 ± 0.017 | 0.283 ± 0.021 |
| antisemitic | soft | 101 | 0.507 ± 0.041 | 0.712 ± 0.049 | 0.344 ± 0.090 |
| anti-Asian | soft | 83 | 0.287 ± 0.039 | 0.770 ± 0.050 | 0.342 ± 0.077 |
| anti-gay | soft | 432 | 0.348 ± 0.016 | 0.753 ± 0.011 | 0.381 ± 0.027 |
| anti-Black | betabin | 368 | 0.359 ± 0.017 | 0.703 ± 0.020 | 0.292 ± 0.026 |
| antisemitic | betabin | 101 | 0.511 ± 0.037 | 0.694 ± 0.047 | 0.303 ± 0.084 |
| anti-Asian | betabin | 83 | 0.270 ± 0.035 | 0.758 ± 0.032 | 0.338 ± 0.050 |
| anti-gay | betabin | 432 | 0.330 ± 0.019 | 0.749 ± 0.013 | 0.375 ± 0.029 |
| anti-Black | probit | 368 | 0.364 ± 0.019 | 0.691 ± 0.015 | 0.276 ± 0.031 |
| antisemitic | probit | 101 | 0.507 ± 0.039 | 0.718 ± 0.040 | 0.353 ± 0.069 |
| anti-Asian | probit | 83 | 0.276 ± 0.034 | 0.753 ± 0.039 | 0.334 ± 0.072 |
| anti-gay | probit | 432 | 0.337 ± 0.019 | 0.733 ± 0.018 | 0.350 ± 0.037 |
