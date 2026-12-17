# DA4BCI

EEG features can shift between recording sessions or participants, making it harder to reuse a trained decoder. **DA4BCI lets you compare 10 domain adaptation methods in R and measure the shift before and after alignment.**

[Quick start](#quick-start) · [Methods](#methods) · [R reference](https://yiming-s.github.io/DA4BCI/reference/) · [DA4BCI-Python](https://github.com/Yiming-S/DA4BCI-Python) · [Citation](https://github.com/Yiming-S/DA4BCI/blob/main/CITATION.cff)

![Source and target EEG features from two sessions and example alignment methods](man/figures/da4bci-cover.svg)

## Installation

Use R 3.5.0 or later. From an R session, run

```r
if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes")
remotes::install_github("Yiming-S/DA4BCI")
```

## Quick start

Start after feature extraction, before training or evaluating a classifier. Use two numeric matrices with one observation per row and the same features in the same column order. The source contains earlier recordings. The target contains the recordings you want to adapt to.

This example changes the scales of three features. CORAL uses unlabeled target observations to match the source covariance to the target covariance.

```r
library(DA4BCI)

# Six simulated trials per session, with the same three features.
source_data <- rbind(c(1, 2, 3), c(2, 0, 1), c(3, 2, 0),
                     c(2, 4, 1), c(0, 2, 3), c(1, 1, 4))
source_data <- scale(source_data, center = TRUE, scale = FALSE)
target_data <- sweep(source_data, 2, c(2, 0.5, 1.5), "*")
fit <- domain_adaptation(source_data, target_data, method = "coral",
                         control = list(lambda = 1e-5))
aligned <- fit$weighted_source_data

gap <- function(x) norm(cov(x) - cov(target_data), "F")
cat(sprintf("Before %.6f  After %.6f\n", gap(source_data), gap(aligned)))
```

```text
Before 6.111107  After 0.000876
```

The gap is the Frobenius norm of the difference between the two sample covariance matrices. A value of zero means that the covariances match. For other methods, use both returned matrices, `weighted_source_data` and `target_data`, since some methods transform both domains.

## Measure distribution shift

`distanceSummary()` compares one pair of matrices. Use the same kernel bandwidth before and after alignment to compare maximum mean discrepancy (MMD).

```r
bandwidth <- sigma_med(source_data, target_data)
for (x in list(source_data, aligned)) {
  print(distanceSummary(x, target_data, sigma = bandwidth,
                        include = c("MMD", "Energy"), format = "table"))
}
```

| Metric | Before | After CORAL |
| --- | ---: | ---: |
| MMD | 0.207036 | 0.173156 |
| Energy distance | 0.665737 | 0.693489 |

The covariance gap and MMD decrease, while energy distance increases. To measure decoder performance, compare predictions with and without adaptation on held-out labels. Restrict target data to features available at the intended prediction time.

The summary also supports `MMD2` (squared MMD), `PAD`, `Geodesic`, `Mahalanobis` and `Wasserstein`. Use `compute_distance_matrix()` for pairwise Euclidean distances. `evaluate_shift()` reports MMD with bandwidth 1 and Wasserstein distance. `compute_mmd()` returns MMD squared.

## Methods

Call `domain_adaptation()` with a lowercase `method` value. For a first comparison, try CORAL for covariance shifts and SA for subspace shifts.

| Method | Argument | Main operation |
| --- | --- | --- |
| Correlation Alignment | `"coral"` | Match the target covariance. |
| Subspace Alignment | `"sa"` | Align principal subspaces. |
| Transfer Component Analysis | `"tca"` | Learn shared kernel components. |
| Maximum Independence Domain Adaptation | `"mida"` | Control dependence on domain labels. |
| Geodesic Flow Kernel | `"gfk"` | Integrate along a path between subspaces. |
| Riemannian Distance alignment | `"rd"` | Rotate covariance eigenvectors. |
| Parallel Transport | `"pt"` | Transport the source covariance and match the target mean. |
| Aligned Riemannian Transport | `"art"` | Align features using shrinkage estimates and Riemannian transport. |
| Optimal Transport | `"ot"` | Map observations using a regularized transport plan. Check `converged` and `residual`. |
| Manifold-based Multi-step Domain Adaptation | `"m3d"` | Refine alignment using source labels and target pseudo-labels. |

OT now selects regularization from the data and allows 1,000 iterations. Check the returned `epsilon`, `converged` and `residual` before using the result. To reproduce the earlier settings, specify `eps` of 0.05 and `maxit` of 500.

For M3D, pass `control = list(source_labels = y)` with one label per source row. For MIDA, use `control = list(max = FALSE)` to penalize domain dependence. The historical default emphasizes dependence. See the [method selection guide](https://github.com/Yiming-S/DA4BCI/blob/main/ALGORITHM_SELECTION_GUIDE.md) for input formats and method assumptions.

## Development and support

Clone this repository and open its root directory. Install `devtools`, then run `devtools::install_deps(dependencies = TRUE)` and `devtools::test()` in R.

Report issues with a minimal simulated example, input dimensions and package versions in [GitHub Issues](https://github.com/Yiming-S/DA4BCI/issues).

## Authors and citation

- [Yiming Shen](https://yimings.com.cn) (maintainer) · [ORCID](https://orcid.org/0009-0004-6282-3755) · yiming.shen001@umb.edu
- David Degras · david.degras@umb.edu

Use the [software citation](https://github.com/Yiming-S/DA4BCI/blob/main/CITATION.cff) and record the exact commit used for an analysis.

[Project page](https://yimings.com.cn/portfolio/2024-r-package-da4bci/) · [Changes](https://github.com/Yiming-S/DA4BCI/blob/main/NEWS.md) · [MIT license](https://github.com/Yiming-S/DA4BCI/blob/main/LICENSE.md)
