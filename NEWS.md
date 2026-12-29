# DA4BCI 0.3.0

The version numbers of the R and Python packages are independent. Version 0.3.0
of the Python package does not yet match the mean in CORAL, and it lacks the
fixes for EEG in volts and for Page-Hinkley described below.

## Changed results

* CORAL and RD outputs change, as do TCA, MIDA and M3D outputs at the default
  settings. Recompute analyses that use them, including classification results.
* CORAL now uses the symmetric square roots of Sun et al. (2016). The earlier
  Cholesky factors matched the target covariance but also rotated the source,
  even for identical domains, and the result depended on the column order.
* CORAL now maps the centered source and adds the target mean, as PT and ART do.
  Before, the covariance map also multiplied the source mean, which could move
  the domains further apart. In the EEG tutorial the distance between the means
  of S001R04 and S001R08 grew from 0.51 to 10.2. Pass `center = FALSE` to map
  the uncentered source.
* RD pairs each source eigenvector with the nearer direction of its target
  eigenvector. Orienting each domain separately could reflect an axis after
  a small change in the data.
* TCA, MIDA and the first stage of M3D now default to the median input
  distance, `sigma_med(source_data, target_data)`, instead of `sigma = 1`.
  With many or widely spread features, a bandwidth of 1 leaves each trial
  similar only to itself, so the components lose the class information. Pass
  `sigma = 1` to reproduce earlier results.
* MIDA now penalizes dependence on the domain by default (`max = FALSE`), the
  objective of Yan et al. (2018). The earlier default rewarded dependence, so
  the domains stayed apart. Pass `max = TRUE` to reproduce earlier results.
* The second stage of M3D now keeps as many components as the first unless you
  set its `k`. The earlier default of 10 could discard the class information
  when the first stage kept more than 10.
* The automatic component count of the first stage of M3D now stays below the
  number of trials in each domain when the second stage is SA. With 30 or fewer
  source or target trials, SA had to discard components, and the class
  information could be lost. Results with more trials in both domains are
  unchanged for the default `max_dim = 30`. A `k` that you set is used as given.

## New features

* New method `lsc`, label-shift centering. It removes the mean of each domain,
  corrected for the class proportions of the target, which it estimates without
  target labels. It needs `source_labels`. In a benchmark on nine EEG datasets
  it helped only participants with well separated classes.
* New functions `recenter_init()` and `recenter_update()` recenter feature
  vectors or covariance matrices one trial at a time, for online decoding.

## Fixes

* EEG in volts now gives the same results as microvolts in CORAL, ART,
  `euclidean_alignment()`, the Riemannian distance of RD and the Mahalanobis
  distance. The same holds for PAD with power in squared volts. Fixed
  tolerances and ridges near 1e-6 swamped such small variances. They now scale
  with the mean variance when it is below 1, and results for larger variances
  are unchanged. Pass `lambda = 1e-5` to CORAL to use the earlier fixed value.
  MIDA still needs rescaled features.
* Page-Hinkley no longer reports the level of a stationary stream as a change.
  The mean started at 0, so a constant stream of 10 raised an alarm after six
  observations. It is now the plain average of the first `1 / (1 - alpha)`
  observations and then forgets old ones as before.
* TCA and MIDA stop when the data give no usable default bandwidth, for
  example when most trials are identical.
* MASS is no longer a dependency.

# DA4BCI 0.2.0

* The supported R version now starts at 4.4.0 to match current MASS builds.
* Pairwise distances recompute nearly coincident rows from coordinate differences.
* The EEG tutorial compares a source-only classifier with CORAL, SA and PT.
  The quick start uses both returned matrices for every comparison.
* PT now uses a symmetric similarity transform to compute the principal
  square root, including when the two covariance matrices do not commute.
* `evaluate_shift()` now reports MMD at bandwidth 1. Older values labeled
  MMD were squared. `compute_mmd()` still returns MMD squared.
* TCA uses a symmetric reduction of the generalized eigenproblem. MIDA
  uses the leading eigenvectors of the centered dependence and variance
  objective. Use the dependence-minimizing mode for domain invariance.
* SA uses sample standard deviations. The two implementations share an
  orientation convention for principal axes. RD reports the covariance
  of the right-multiplied features using the regularized source covariance.
* A shared seeded permutation makes the bandwidth subsample and stratified
  domain-classification folds reproducible across R and Python. OT removes
  large row and column cost offsets before computing its kernel.
* Uniform Wasserstein transport now uses integer masses before normalization.
  Principal angles use residuals to retain precision near zero.
* OT now scales its default regularization to the costs and allows 1,000
  iterations. To select the earlier settings, pass `eps = 0.05` and
  `maxit = 500`. Check the convergence flag in either case.
* M3D and GFK suppress numerical noise in null-space directions before
  taking square roots.
* These changes affect numerical results. Recompute affected analyses.

# DA4BCI 0.1.0

## Fixed (correctness — ported from DA4BCI-Python, verified by a cross-language golden test)

> These change the numerical output of GFK, CORAL, the Grassmann geodesic
> distance, and any RBF-based metric / KMM weight. Re-run any analysis that used
> the previous versions.

* **GFK was not a valid geodesic flow.** `domain_adaptation_gfk` built the kernel
  from `t(U0) %*% U1` on the *full* orthonormal bases, which is always orthogonal,
  so the principal angles were structurally trivial and `G` was effectively the
  identity (a no-op) or numerical noise. It now uses the principal angles between
  the source/target PCA *subspaces* with the complete geodesic-flow integral
  (lambda1/lambda2/lambda3 terms), clamps the subspace dimension to each domain's
  usable rank, and projects features by `G^(1/2)`.
* **CORAL whitened the source with the wrong Cholesky factor.** It used R's upper
  factor `chol(solve(cov_source))` directly, so the source was not whitened and
  the aligned covariance did not match the target. It now uses the lower factor
  `t(chol(...))`; the aligned covariance matches the target to the regularization
  floor.
* **`compute_geodesic` crashed for unequal sample sizes.** It built the subspace
  basis in *sample* space (`qr.Q`, shape `n x d`), requiring `n_s == n_t`. It now
  uses the feature-space right singular vectors (shape `p x d`), well-defined for
  any sample sizes, with the default subspace dimension taken from the *centered*
  rank.
* **`sigma_med` is now reproducible by default** (`seed = 0` instead of `NULL`),
  so the RBF bandwidth — and every MMD / KMM value built on it — no
  longer changes run-to-run when the inputs are subsampled.

Initial release.

* Unified interface to ten domain-adaptation methods for aligning EEG feature
  distributions across BCI sessions and subjects: subspace alignment (`domain_adaptation_sa`),
  CORAL (`domain_adaptation_coral`), geodesic flow kernel (`domain_adaptation_gfk`),
  transfer component analysis (`domain_adaptation_tca`), maximum independence DA
  (`domain_adaptation_mida`), Riemannian rotation (`domain_adaptation_riemannian`),
  parallel transport (`domain_adaptation_pt`), aligned Riemannian transport
  (`domain_adaptation_art`), optimal transport (`domain_adaptation_ot`), and the
  class-aware multi-stage method (`domain_adaptation_m3d`).
* Distribution-shift metrics: `compute_mmd`, `compute_energy`, `compute_wasserstein`,
  `compute_mahalanobis`, plus `distanceSummary`, `evaluate_shift`, and `proxy_a_distance`.
* Supporting utilities: `euclidean_alignment`, `kmm_weights`, `label_shift_em`,
  Page-Hinkley drift detection (`ph_init`/`ph_update`), and before/after PCA/t-SNE
  visualization (`plot_data_comparison`).
* Algorithm-selection guidance in `ALGORITHM_SELECTION_GUIDE.md`.
