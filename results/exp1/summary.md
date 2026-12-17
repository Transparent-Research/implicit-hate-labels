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

## Linear heads on frozen embeddings (unclear_is_no)

No hidden layer: each head is linear in the embedding; 5 seeds. Severity variants are in severity_linear.md.

| scope | head | n | NLL per vote ↓ | ECE ↓ | split AUC ↑ | spread ρ ↑ |
|---|---|---|---|---|---|---|
| all | majority | 3449 | 0.419 ± 0.009 | 0.019 ± 0.004 | 0.754 ± 0.003 | 0.403 ± 0.007 |
| all | soft | 3449 | 0.414 ± 0.008 | 0.014 ± 0.003 | 0.763 ± 0.003 | 0.418 ± 0.008 |
| all | betabin | 3449 | 0.404 ± 0.006 | 0.013 ± 0.002 | 0.774 ± 0.002 | 0.441 ± 0.004 |
| all | probit | 3449 | 0.409 ± 0.007 | 0.014 ± 0.004 | 0.749 ± 0.003 | 0.394 ± 0.005 |

## Fine-tuned encoder (unclear_is_no)

ModernBERT-large fine-tuned end to end per head; 3 seeds. The +sev heads add leak-free rater severity and are scored given each comment's actual raters; their ECE uses the vote fraction for an average rater (severity 0).

Run metadata: `{"encoder": "answerdotai/ModernBERT-large", "epochs": 2, "batch_size": 32, "lr": 2e-05, "max_length": 256, "device": "cuda", "torch": "2.14.1+cu130", "gpu": "NVIDIA GB10", "cuda": "13.0"}`

| scope | head | n | NLL per vote ↓ | ECE ↓ | split AUC ↑ | spread ρ ↑ |
|---|---|---|---|---|---|---|
| all | majority | 3455 | 0.391 ± 0.020 | 0.040 ± 0.022 | 0.804 ± 0.011 | 0.490 ± 0.019 |
| all | soft | 3455 | 0.379 ± 0.008 | 0.027 ± 0.014 | 0.808 ± 0.004 | 0.497 ± 0.009 |
| all | betabin | 3455 | 0.374 ± 0.005 | 0.022 ± 0.007 | 0.810 ± 0.002 | 0.501 ± 0.004 |
| all | probit | 3455 | 0.375 ± 0.010 | 0.025 ± 0.005 | 0.809 ± 0.009 | 0.497 ± 0.016 |
| all | soft+sev | 3455 | 0.359 ± 0.006 | 0.030 ± 0.008 | 0.819 ± 0.008 | 0.514 ± 0.012 |
| all | probit+sev | 3455 | 0.356 ± 0.005 | 0.037 ± 0.011 | 0.821 ± 0.007 | 0.519 ± 0.010 |

By focus group:

| scope | head | n | NLL per vote ↓ | split AUC ↑ | spread ρ ↑ |
|---|---|---|---|---|---|
| anti-Black | majority | 432 | 0.392 ± 0.008 | 0.745 ± 0.013 | 0.389 ± 0.030 |
| antisemitic | majority | 117 | 0.514 ± 0.072 | 0.782 ± 0.049 | 0.455 ± 0.055 |
| anti-Asian | majority | 95 | 0.284 ± 0.033 | 0.821 ± 0.041 | 0.455 ± 0.087 |
| anti-gay | majority | 485 | 0.355 ± 0.032 | 0.783 ± 0.011 | 0.447 ± 0.018 |
| anti-Black | soft | 432 | 0.393 ± 0.004 | 0.747 ± 0.005 | 0.396 ± 0.006 |
| antisemitic | soft | 117 | 0.483 ± 0.058 | 0.793 ± 0.050 | 0.458 ± 0.085 |
| anti-Asian | soft | 95 | 0.275 ± 0.038 | 0.835 ± 0.037 | 0.481 ± 0.077 |
| anti-gay | soft | 485 | 0.338 ± 0.024 | 0.774 ± 0.010 | 0.432 ± 0.021 |
| anti-Black | betabin | 432 | 0.373 ± 0.016 | 0.764 ± 0.016 | 0.425 ± 0.013 |
| antisemitic | betabin | 117 | 0.479 ± 0.059 | 0.799 ± 0.061 | 0.472 ± 0.126 |
| anti-Asian | betabin | 95 | 0.268 ± 0.027 | 0.837 ± 0.030 | 0.485 ± 0.070 |
| anti-gay | betabin | 485 | 0.331 ± 0.013 | 0.778 ± 0.016 | 0.438 ± 0.028 |
| anti-Black | probit | 432 | 0.378 ± 0.011 | 0.748 ± 0.023 | 0.400 ± 0.029 |
| antisemitic | probit | 117 | 0.490 ± 0.052 | 0.784 ± 0.037 | 0.438 ± 0.079 |
| anti-Asian | probit | 95 | 0.276 ± 0.027 | 0.821 ± 0.055 | 0.461 ± 0.107 |
| anti-gay | probit | 485 | 0.333 ± 0.013 | 0.790 ± 0.020 | 0.454 ± 0.033 |
| anti-Black | soft+sev | 432 | 0.381 ± 0.012 | 0.766 ± 0.020 | 0.426 ± 0.027 |
| antisemitic | soft+sev | 117 | 0.463 ± 0.045 | 0.810 ± 0.037 | 0.490 ± 0.081 |
| anti-Asian | soft+sev | 95 | 0.261 ± 0.038 | 0.859 ± 0.038 | 0.517 ± 0.077 |
| anti-gay | soft+sev | 485 | 0.323 ± 0.013 | 0.784 ± 0.031 | 0.448 ± 0.051 |
| anti-Black | probit+sev | 432 | 0.382 ± 0.011 | 0.766 ± 0.021 | 0.431 ± 0.022 |
| antisemitic | probit+sev | 117 | 0.456 ± 0.047 | 0.807 ± 0.038 | 0.488 ± 0.063 |
| anti-Asian | probit+sev | 95 | 0.253 ± 0.022 | 0.863 ± 0.037 | 0.526 ± 0.070 |
| anti-gay | probit+sev | 485 | 0.319 ± 0.012 | 0.788 ± 0.032 | 0.453 ± 0.054 |
