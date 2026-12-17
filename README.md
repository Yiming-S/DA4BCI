If you used version 0.2.0 of the R package, cite the archived release.

> Shen, Y., & Degras, D. (2026). *DA4BCI* (v0.2.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25343488](https://doi.org/10.5281/zenodo.25343488)

# DA4BCI

Version 0.2.0

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25343487.svg)](https://doi.org/10.5281/zenodo.25343487) [![Tests](https://github.com/Yiming-S/DA4BCI/actions/workflows/R-CMD-check.yaml/badge.svg?branch=main)](https://github.com/Yiming-S/DA4BCI/actions/workflows/R-CMD-check.yaml) [![R version](https://img.shields.io/badge/R-4.4.0%2B-2557a7)](#installation) [![MIT license](https://img.shields.io/badge/license-MIT-13795b)](https://github.com/Yiming-S/DA4BCI/blob/main/LICENSE.md) [![Documentation](https://img.shields.io/badge/docs-R_reference-325570)](https://yiming-s.github.io/DA4BCI/reference/) [![Compare R and Python](https://img.shields.io/badge/R_%2B_Python-validation_guide-535a76)](https://github.com/Yiming-S/DA4BCI-Python/blob/main/validation/README.md)

EEG features can shift across recording sessions or participants. **DA4BCI lets you compare 10 domain adaptation methods in R and measure how the distributions change.**

[Install](#installation) · [Quick start](#quick-start) · [EEG tutorial](https://github.com/Yiming-S/DA4BCI/blob/main/examples/eeg/README.md) · [Methods](#methods) · [R reference](https://yiming-s.github.io/DA4BCI/reference/) · [Python version](https://github.com/Yiming-S/DA4BCI-Python) · [Citation](#authors-and-citation)

![CORAL aligns the covariance ellipses of six simulated trials. The three-feature gap falls from 6.111107 to 0.000876.](man/figures/da4bci-cover.svg)

The plot shows the first two features of the quick start on identical axes. The ellipses show one standard deviation along the principal axes. The covariance gap uses all three features.

## Installation

Use R 4.4.0 or later. The current CRAN builds of [MASS](https://cran.r-project.org/package=MASS) and [transport](https://cran.r-project.org/package=transport) require R 4.4.0 and 4.1 respectively. The examples were tested locally with R 4.4.2. Run this in R.

```r
if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes")
remotes::install_github("Yiming-S/DA4BCI")
library(DA4BCI)
packageVersion("DA4BCI")
```

## Quick start

Start with **two numeric feature matrices**. Each row is a trial. Keep the same columns in the same order. The two domains can have different numbers of trials. For raw EEG files, start with the [feature extraction example](https://github.com/Yiming-S/DA4BCI/blob/main/examples/eeg/README.md).

The example changes the scale of three features. CORAL uses unlabeled target trials to align the source covariance with the target covariance.

```r
library(DA4BCI)

source_data <- rbind(c(1, 2, 3), c(2, 0, 1), c(3, 2, 0),
                     c(2, 4, 1), c(0, 2, 3), c(1, 1, 4))
source_data <- scale(source_data, center = TRUE, scale = FALSE)
target_data <- sweep(source_data, 2, c(2, 0.5, 1.5), "*")

fit <- domain_adaptation(source_data, target_data, method = "coral")
Xs <- fit$weighted_source_data
Xt <- fit$target_data
gap <- function(a, b) norm(cov(a) - cov(b), "F")
cat(sprintf("Before %.6f  After %.6f\n",
            gap(source_data, target_data), gap(Xs, Xt)))
```

```text
Before 6.111107  After 0.000876
```

The gap is the Frobenius norm of the difference between the sample covariances. **Always pair the two matrices returned by the same call.** CORAL keeps the target unchanged. SA and several other methods transform it.

### Measure distribution shift

Keep the same kernel bandwidth before and after CORAL when comparing maximum mean discrepancy (MMD).

```r
bandwidth <- sigma_med(source_data, target_data)
metrics <- function(a, b) {
  unlist(distanceSummary(a, b, sigma = bandwidth, include = c("MMD", "Energy")))
}
round(rbind(Before = metrics(source_data, target_data), After = metrics(Xs, Xt)), 6)
```

| Metric | Before | After CORAL |
| --- | ---: | ---: |
| MMD | 0.207036 | 0.173156 |
| Energy distance | 0.665737 | 0.693489 |

Here MMD decreases while energy distance increases. Neither metric measures classification accuracy. The summary also supports `MMD2`, `PAD`, `Geodesic`, `Mahalanobis` and `Wasserstein`. `compute_mmd()` returns MMD squared. `evaluate_shift()` reports MMD with bandwidth 1 and Wasserstein distance.

### Switch methods

Subspace alignment (SA) below returns two 6 × 2 matrices. Comparing either output to the original three-column target would mix different feature spaces.

```r
sa <- domain_adaptation(source_data, target_data, method = "sa", control = list(k = 2))
dim(sa$weighted_source_data)
dim(sa$target_data)
```

## Working with EEG

For example, seven channels and two frequency bands give 14 features per trial. Train a classifier on the returned source features and their original labels. Predict on the returned target features. Keep target labels for scoring.

The [EEG tutorial](https://github.com/Yiming-S/DA4BCI/blob/main/examples/eeg/README.md) includes 45 trials from three recordings, a ridge LDA baseline, CORAL, SA and PT. After installing the package, run this command from a local copy of this repository. The included feature table works offline.

```sh
Rscript --vanilla examples/eeg/tutorial.R
```

The example uses an entire unlabeled target run during adaptation. For online use, restrict adaptation to observations available when making each prediction.

## Methods

[Choose a method by shift type and available labels](https://github.com/Yiming-S/DA4BCI/blob/main/ALGORITHM_SELECTION_GUIDE.md) · [R reference](https://yiming-s.github.io/DA4BCI/reference/)

Call `domain_adaptation()` with the argument shown below. Here `p` is the input feature count. The output column count applies to both matrices. None of the ten methods requires target class labels.

| Method | Argument | When to use it | Source labels | Target transformed | Columns |
| --- | --- | --- | --- | --- | --- |
| Correlation Alignment | `coral` | Variances or correlations change | No | No | p |
| Subspace Alignment | `sa` | Principal directions change | No | Yes | Up to k |
| Transfer Component Analysis | `tca` | Learn shared kernel components | No | Yes | Up to k |
| Maximum Independence Domain Adaptation | `mida` | Control dependence on domain identity | No | Yes | Up to k |
| Geodesic Flow Kernel | `gfk` | Integrate between PCA subspaces | No | Yes | p |
| Riemannian Distance alignment | `rd` | Rotate covariance eigenvectors | No | No | p |
| Parallel Transport | `pt` | Align the mean and shrinkage covariance | No | No | p |
| Aligned Riemannian Transport | `art` | Transport shrinkage covariance estimates | No | No | p |
| Optimal Transport | `ot` | Map observations via a transport plan | No | No | p |
| Multi-step adaptation | `m3d` | Refine alignment using class structure | Yes | Yes | Final projection size |

- M3D takes `control = list(source_labels = y)` with one label per source observation.
- MIDA emphasizes domain dependence by default. To penalize it, use `control = list(max = FALSE)`.
- For OT, check `converged` and `residual` before using the output. The selected regularization is returned as `epsilon`.

## Validation and reproducibility

[Compare R and Python](https://github.com/Yiming-S/DA4BCI-Python/blob/main/validation/README.md) on identical features or start from the same EDF recordings. The [synthetic benchmark](https://github.com/Yiming-S/DA4BCI-Python/tree/main/benchmark) measures changes in feature distributions. Compare decoders on held-out labels when choosing a method, especially if the methods change scale or dimension.

The install command above follows the default branch. To reproduce an analysis, record the commit SHA and dependency versions. Set `sha` to the full commit ID and run `remotes::install_github("Yiming-S/DA4BCI", ref = sha)`.

## Development and support

Clone this repository and open its root directory. Install `devtools`, then run `devtools::install_deps(dependencies = TRUE)` and `devtools::test()` in R.

Report issues with a minimal simulated example, input dimensions and package versions in [GitHub Issues](https://github.com/Yiming-S/DA4BCI/issues).

## Authors and citation

- [Yiming Shen](https://yimings.com.cn) (maintainer) · [ORCID](https://orcid.org/0009-0004-6282-3755) · yiming.shen001@umb.edu
- David Degras · david.degras@umb.edu

If you used version 0.2.0 of the R package, cite the archived release.

> Shen, Y., & Degras, D. (2026). *DA4BCI* (v0.2.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25343488](https://doi.org/10.5281/zenodo.25343488)

[Version 0.2.0 on Zenodo](https://zenodo.org/records/25343488) · [All versions](https://doi.org/10.5281/zenodo.25343487) · [Citation metadata](https://github.com/Yiming-S/DA4BCI/blob/main/CITATION.cff)

Run `citation("DA4BCI")` in R for the citation of your installed package.

[Project page](https://yimings.com.cn/portfolio/2024-r-package-da4bci/) · [Changes](https://github.com/Yiming-S/DA4BCI/blob/main/NEWS.md) · [MIT license](https://github.com/Yiming-S/DA4BCI/blob/main/LICENSE.md)
