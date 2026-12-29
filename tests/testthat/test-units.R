# test-units.R
# EEG readers can return volts, so variances near 1e-10 must give the same
# result as microvolts. The ridges are 1e-6 of the mean variance for small units
# and less for large ones, so the covariances here are well conditioned.

unit_mix <- function(n, p) {
  10 * matrix(rnorm(n * p), n, p) %*% (diag(p) + 0.3 * matrix(rnorm(p * p), p, p))
}

unit_pair <- function() {
  set.seed(10)
  list(x = unit_mix(200, 6) + 5, y = unit_mix(180, 6) %*% diag(c(1, 2, 1, 0.5, 1, 3)))
}

unit_covariances <- function() {
  set.seed(11)
  replicate(8, cov(unit_mix(300, 4)), simplify = FALSE)
}

# 1e-6 converts microvolts to volts. 1e-12 does the same for power features.
unit_scales <- c(1e-6, 1e-12)

largest_gap <- function(actual, expected) max(abs(actual - expected)) / max(abs(expected))

test_that("covariance methods do not depend on the unit", {
  d <- unit_pair()
  for (method in c("coral", "art", "pt", "rd")) {
    expected <- domain_adaptation(d$x, d$y, method)$weighted_source_data
    # The default regularization of CORAL is up to twice as strong for small units.
    tolerance <- if (method == "coral") 1e-2 else 1e-3
    for (s in unit_scales) {
      actual <- domain_adaptation(d$x * s, d$y * s, method)$weighted_source_data / s
      expect_lt(largest_gap(actual, expected), tolerance, label = paste(method, s))
    }
  }
})

test_that("scale-free distances do not depend on the unit", {
  d <- unit_pair()
  distance <- function(s) domain_adaptation_riemannian(d$x * s, d$y * s)$riemannian_distance
  metrics <- function(s) unlist(distanceSummary(
    d$x * s, d$y * s, include = c("Mahalanobis", "PAD", "Geodesic")))
  for (s in unit_scales) {
    expect_equal(distance(s), distance(1), tolerance = 1e-3)
    expect_equal(metrics(s), metrics(1), tolerance = 1e-6)
  }
})

test_that("SPD functions do not depend on the unit", {
  covs <- unit_covariances()
  small <- lapply(covs, `*`, 1e-12)
  expect_lt(largest_gap(riemannian_mean(small) * 1e12, riemannian_mean(covs)), 1e-4)
  for (pow in c(0.5, -0.5, -1, 2)) {
    expect_lt(largest_gap(matrix_power(small[[1]], pow) * 1e12^pow,
                          matrix_power(covs[[1]], pow)), 1e-3, label = paste("power", pow))
  }
})

test_that("euclidean_alignment whitens volts", {
  # One weak channel among correlated ones gives a small eigenvalue.
  set.seed(12)
  mix <- diag(6) + 0.9
  trials <- replicate(20, 1e-6 * mix %*% (c(10, 10, 10, 10, 10, 0.5) *
                                            matrix(rnorm(6 * 480), 6)), simplify = FALSE)
  covs <- lapply(euclidean_alignment(trials), function(X) tcrossprod(X) / (ncol(X) - 1))
  expect_equal(Reduce(`+`, covs) / length(covs), diag(6), tolerance = 1e-8)
})
