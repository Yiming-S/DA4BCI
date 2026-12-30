# DA4BCI

Version 0.3.0

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25343487.svg)](https://doi.org/10.5281/zenodo.25343487) [![Tests](https://github.com/Yiming-S/DA4BCI/actions/workflows/R-CMD-check.yaml/badge.svg?branch=main)](https://github.com/Yiming-S/DA4BCI/actions/workflows/R-CMD-check.yaml) [![R version](https://img.shields.io/badge/R-4.4.0%2B-2557a7)](#installation) [![MIT license](https://img.shields.io/badge/license-MIT-13795b)](https://github.com/Yiming-S/DA4BCI/blob/main/LICENSE.md) [![Documentation](https://img.shields.io/badge/docs-R_reference-325570)](https://yiming-s.github.io/DA4BCI/reference/) [![Compare R and Python](https://img.shields.io/badge/R_%2B_Python-validation_guide-535a76)](https://github.com/Yiming-S/DA4BCI-Python/blob/main/validation/README.md)

**DA4BCI is an R package for EEG domain adaptation in brain-computer interfaces (BCIs).** Compare 11 methods for aligning features across recording sessions or participants. Measure distribution shift before and after alignment with maximum mean discrepancy (MMD), energy distance or Wasserstein distance.

[Install](#installation) · [Quick start](#quick-start) · [EEG tutorial](https://github.com/Yiming-S/DA4BCI/blob/main/examples/eeg/README.md) · [Choose a method](https://yiming-s.github.io/DA4BCI/ALGORITHM_SELECTION_GUIDE.html) · [R reference](https://yiming-s.github.io/DA4BCI/reference/) · [Python documentation](https://yiming-s.github.io/DA4BCI-Python/) · [Citation](https://yiming-s.github.io/DA4BCI/authors.html#citation)

![CORAL aligns the covariance ellipses of six simulated trials. The three-feature gap falls from 6.111107 to 0.000058.](man/figures/da4bci-cover.svg)

The plot shows the first two features of the quick start on identical axes. The ellipses show one standard deviation along the principal axes. The covariance gap uses all three features.

## From EEG trials to features in R

If your EEG signals need whitening, fit the transform on the training session with [eegwhiten](https://yiming-s.github.io/eegwhiten/). Use [BCIFeatR](https://yiming-s.github.io/BCIFeatR/) to fit spatial filters on the training trials. Reuse the fitted transforms on the next session, then pass both feature matrices to DA4BCI, with one row per trial.

[Follow the cross-session classification tutorial](https://yimings.com.cn/eeg-cross-session-classification-in-r/) · [DA4BCI project overview](https://yimings.com.cn/portfolio/2024-r-package-da4bci/)

## Installation

Use R 4.4.0 or later. The examples were tested locally with R 4.4.2. Run this in R.

```r
if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes")
remotes::install_github("Yiming-S/DA4BCI")
library(DA4BCI)
packageVersion("DA4BCI")
```

## Quick start

Start with **two numeric feature matrices**. The two sessions can have different numbers of trials. Keep the features in the same order. For an example with band power, see the [PhysioNet feature extraction example](https://github.com/Yiming-S/DA4BCI/blob/main/examples/eeg/README.md).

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
Before 6.111107  After 0.000058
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
| MMD | 0.207036 | 0.015587 |
| Energy distance | 0.665737 | 0.263359 |

Both distances decrease here. Neither metric measures classification accuracy. The summary also supports `MMD2`, `PAD`, `Geodesic`, `Mahalanobis` and `Wasserstein`. `compute_mmd()` returns MMD squared. `evaluate_shift()` reports MMD with bandwidth 1 and Wasserstein distance.

### Switch methods

Subspace alignment (SA) below returns two 6 × 2 matrices. Comparing either output to the original three-column target would mix different feature spaces.

```r
sa <- domain_adaptation(source_data, target_data, method = "sa", control = list(k = 2))
dim(sa$weighted_source_data)
dim(sa$target_data)
```

## Cross-session EEG decoding and cross-subject transfer

Use a later session from the same participant or a recording from a different participant as the target. After alignment, train your classifier on the returned source features and their original labels. Predict on the paired target features and use target labels only for scoring.

### Motor imagery example

The [EEG tutorial](https://github.com/Yiming-S/DA4BCI/blob/main/examples/eeg/README.md) uses 45 motor imagery trials from three [PhysioNet recordings](https://yiming-s.github.io/DA4BCI/DATA.html). Log power in two frequency bands across seven channels gives 14 features per trial. Compare ridge linear discriminant analysis (LDA) with and without CORAL, subspace alignment or parallel transport.

After installing the package, run this command from a local copy of the repository. The included feature table works offline.

```sh
Rscript --vanilla examples/eeg/tutorial.R
```

This example uses the entire unlabeled target run during adaptation.

To compare band power with spatial filters on motor imagery data, see the [BCIFeatR guide to choosing EEG features](https://yiming-s.github.io/BCIFeatR/ALGORITHM_SELECTION_GUIDE.html).

### Online EEG decoding

`recenter_update()` recenters one trial at a time from the current and earlier trials, without labels. It accepts a feature vector or a trial covariance matrix.

```r
state <- recenter_init(reference = colMeans(source_data), weight = 5, rate = 0.05)
for (i in seq_len(nrow(target_data))) {
  step <- recenter_update(state, target_data[i, ])
  state <- step$state
  features <- step$output  # pass these to your classifier
}
```

Train the classifier on the source features minus their mean. For covariance matrices, `step$transform %*% trial` gives the aligned EEG trial. On six EEG datasets not used to choose these settings, online recentering was as accurate as recentering with the complete session ([benchmark](https://github.com/Yiming-S/DA4BCI-Python/blob/main/benchmark/real_eeg/README.md)).

## Methods

[Choose a method by shift type and available labels](https://yiming-s.github.io/DA4BCI/ALGORITHM_SELECTION_GUIDE.html) · [R reference](https://yiming-s.github.io/DA4BCI/reference/)

Call `domain_adaptation()` with the argument shown below. Here `p` is the input feature count. The output column count applies to both matrices. None of the eleven methods requires target class labels.

| Method | Argument | When to use it | Source labels | Target transformed | Columns |
| --- | --- | --- | --- | --- | --- |
| Correlation Alignment | `coral` | Means, variances or correlations change | No | No | p |
| Subspace Alignment | `sa` | Principal directions change | No | Yes | Up to k |
| Transfer Component Analysis | `tca` | Learn shared kernel components | No | Yes | Up to k |
| Maximum Independence Domain Adaptation | `mida` | Control dependence on domain identity | No | Yes | Up to k |
| Geodesic Flow Kernel | `gfk` | Integrate between PCA subspaces | No | Yes | p |
| Riemannian Distance alignment | `rd` | Rotate covariance eigenvectors | No | No | p |
| Parallel Transport | `pt` | Align the mean and shrinkage covariance | No | No | p |
| Aligned Riemannian Transport | `art` | Transport shrinkage covariance estimates | No | No | p |
| Optimal Transport | `ot` | Map observations via a transport plan | No | No | p |
| Multi-step adaptation | `m3d` | Refine alignment using class structure | Yes | Yes | Final projection size |
| Label-shift centering | `lsc` | Remove a mean shift when the target has other class proportions | Yes | Yes | p |

- M3D and LSC take `control = list(source_labels = y)` with one label per source observation.
- LSC only helps when the classes are well separated. On six EEG datasets not used to design it, LSC gained about 3 points of balanced accuracy over centering across sessions for participants decoded above 80%, with an 80:20 target. For most participants it gave the same accuracy as centering ([benchmark](https://github.com/Yiming-S/DA4BCI-Python/blob/main/benchmark/real_eeg/README.md)).
- MIDA penalizes dependence on the domain by default. To reward it instead, use `control = list(max = TRUE)`, the default up to version 0.2.0.
- For OT, check `converged` and `residual` before using the output. The selected regularization is returned as `epsilon`.

## Validation and reproducibility

[Compare R and Python](https://github.com/Yiming-S/DA4BCI-Python/blob/main/validation/README.md) on identical features or start from the same EDF recordings. The [synthetic benchmark](https://github.com/Yiming-S/DA4BCI-Python/tree/main/benchmark) measures changes in feature distributions. Compare decoders on held-out labels when choosing a method, especially if the methods change scale or dimension.

The install command above follows the default branch. To reproduce an analysis, record the commit SHA and dependency versions. Set `sha` to the full commit ID and run `remotes::install_github("Yiming-S/DA4BCI", ref = sha)`.

## Development and support

Clone this repository and open its root directory. Install `devtools`, then run `devtools::install_deps(dependencies = TRUE)` and `devtools::test()` in R.

To rebuild the documentation and sitemap, install `pkgdown` and run `Rscript --vanilla pkgdown/build-site.R` from the repository root.

Report issues with a minimal simulated example, input dimensions and package versions in [GitHub Issues](https://github.com/Yiming-S/DA4BCI/issues).

## Authors and citation

- [Yiming Shen](https://yimings.com.cn) (maintainer) · [ORCID](https://orcid.org/0009-0004-6282-3755) · sym0574@gmail.com
- David Degras · david.degras@umb.edu

If you used the R package, cite the archived release and give the version. This DOI covers all versions.

> Shen, Y., & Degras, D. (2026). *DA4BCI* (v0.3.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25343487](https://doi.org/10.5281/zenodo.25343487)

[All versions on Zenodo](https://doi.org/10.5281/zenodo.25343487) · [Citation metadata](https://github.com/Yiming-S/DA4BCI/blob/main/CITATION.cff)

Run `citation("DA4BCI")` in R for the citation of your installed package.

[Project page](https://yimings.com.cn/portfolio/2024-r-package-da4bci/) · [Changes](https://github.com/Yiming-S/DA4BCI/blob/main/NEWS.md) · [MIT license](https://github.com/Yiming-S/DA4BCI/blob/main/LICENSE.md)
