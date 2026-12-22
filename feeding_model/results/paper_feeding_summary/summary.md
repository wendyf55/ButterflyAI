# Feeding classifier: numbers for Results 3.1

## Table 2 (five-fold cross-validation, mean ± SD across folds)

| Model | Accuracy (real) | Feeding precision | Feeding recall | Non-feeding precision | Non-feeding recall | CPDA images classified as non-feeding |
|---|---|---|---|---|---|---|
| Baseline (real only) | 0.969 ± 0.009 | 0.979 ± 0.006 | 0.962 ± 0.022 | 0.959 ± 0.022 | 0.977 ± 0.007 | 0.305 ± 0.137 (166/553) |
| CPDA model | 0.966 ± 0.003 | 0.974 ± 0.011 | 0.961 ± 0.013 | 0.958 ± 0.013 | 0.971 ± 0.013 | 0.934 ± 0.033 (517/553) |

McNemar (real photos, n = 4,077): right only for baseline 81, right only for CPDA 68, exact two-sided p = 0.326

## Table 3 (final CPDA model, 95% Wilson CI)

| Test set | F / N | Accuracy | Feeding precision | Feeding recall | Non-feeding precision | Non-feeding recall |
|---|---|---|---|---|---|---|
| test1 / overall | 4,127 / 2,226 | 0.818 (0.808–0.827) | 0.922 (0.913–0.931) | 0.785 (0.773–0.798) | 0.688 (0.671–0.705) | 0.877 (0.863–0.890) |
| test1 / bimby_collection | 1,155 / 152 | 0.705 (0.680–0.730) | 0.926 (0.907–0.941) | 0.725 (0.698–0.750) | 0.211 (0.174–0.253) | 0.559 (0.480–0.636) |
| test1 / inat_2024 | 831 / 2,053 | 0.829 (0.815–0.842) | 0.731 (0.698–0.762) | 0.644 (0.611–0.676) | 0.862 (0.847–0.876) | 0.904 (0.891–0.916) |
| test1 / inat_2024_gold | 2,141 / 21 | 0.870 (0.855–0.884) | 0.995 (0.991–0.997) | 0.873 (0.858–0.886) | 0.042 (0.024–0.072) | 0.571 (0.365–0.755) |
| ontario / overall | 1,230 / 1,555 | 0.775 (0.759–0.790) | 0.830 (0.804–0.853) | 0.618 (0.590–0.645) | 0.749 (0.728–0.768) | 0.900 (0.884–0.914) |
