# test-lsc.R
# Tests for label-shift centering (LSC)

# Balanced source classes; target classes with the given counts and a mean shift.
lsc_domains <- function(counts, seed = 1, n_s = 60, p = 6, distance = 2.5, shift = 2) {
  set.seed(seed)
  size <- length(counts)
  means <- matrix(0, size, p)
  if (size > 2) diag(means) <- distance else means[2, 1] <- distance
  labels <- rep(seq_len(size), each = n_s)
  truth <- rep(seq_len(size), counts)
  offset <- shift * rnorm(p)
  noise <- function(n) matrix(rnorm(n * p), n, p)
  list(src = noise(length(labels)) + means[labels, ], labels = labels, truth = truth,
       tgt = sweep(noise(length(truth)) + means[truth, ], 2, offset, "+"), offset = offset)
}

center <- function(x) sweep(x, 2, colMeans(x))

# Balanced accuracy of a shrinkage LDA with equal priors.
lsc_accuracy <- function(a, labels, b, truth) {
  size <- max(labels)
  means <- rowsum(a, labels) / tabulate(labels)
  w <- solve(DA4BCI:::LW_covariance(a - means[labels, ]), t(means))
  score <- sweep(b %*% w, 2, colSums(t(means) * w) / 2)
  mean(tapply(max.col(score) == truth, factor(truth, seq_len(size)), mean))
}

# Mean balanced accuracy minus that of ordinary centering.
lsc_gain <- function(counts, ...) {
  mean(vapply(1:20, function(seed) {
    d <- lsc_domains(counts, seed, ...)
    fit <- domain_adaptation_lsc(d$src, d$labels, d$tgt)
    lsc_accuracy(fit$weighted_source_data, d$labels, fit$target_data, d$truth) -
      lsc_accuracy(center(d$src), d$labels, center(d$tgt), d$truth)
  }, numeric(1)))
}

test_that("LSC beats centering when the target is imbalanced", {
  expect_gt(lsc_gain(c(80, 20)), 0.02)
  expect_gt(lsc_gain(c(20, 80)), 0.02)
  expect_gt(lsc_gain(c(90, 15, 15), distance = 3.5), 0.03)
  expect_gt(lsc_gain(c(80, 20), n_s = 40, p = 120, distance = 5), 0.02)
})

test_that("LSC is close to centering when the target is balanced", {
  expect_gt(lsc_gain(c(50, 50)), -0.01)
})

test_that("LSC recovers the shift and the class proportions", {
  d <- lsc_domains(c(400, 100), n_s = 300, distance = 4)
  fit <- domain_adaptation_lsc(d$src, d$labels, d$tgt)
  removed <- d$tgt[1, ] - fit$target_data[1, ]
  expect_lt(max(abs(removed - colMeans(d$src) - d$offset)), 0.25)
  expect_lt(max(abs(fit$target_priors - c(0.8, 0.2))), 0.03)
  expect_identical(fit$classes, 1:2)
  expect_true(fit$converged)
})

test_that("a strong LSC prior gives ordinary centering", {
  d <- lsc_domains(c(80, 20))
  fit <- domain_adaptation_lsc(d$src[21:120, ], d$labels[21:120], d$tgt, prior_strength = 1e12)
  expect_equal(fit$target_priors, c(0.4, 0.6), tolerance = 1e-6)
  expect_equal(fit$target_data, center(d$tgt), tolerance = 1e-6)
})

test_that("LSC only translates", {
  d <- lsc_domains(c(80, 20))
  colnames(d$src) <- colnames(d$tgt) <- letters[1:6]
  fit <- domain_adaptation_lsc(d$src, d$labels, d$tgt)
  expect_equal(fit$weighted_source_data, center(d$src))
  moved <- d$tgt - fit$target_data
  expect_equal(moved, moved[rep(1, 100), ])
  expect_identical(colnames(fit$target_data), letters[1:6])
})

test_that("LSC does not depend on location, units, label names or trial order", {
  d <- lsc_domains(c(80, 20))
  out <- domain_adaptation_lsc(d$src, d$labels, d$tgt)$target_data
  target <- function(...) domain_adaptation_lsc(...)$target_data
  scale <- 10^(-3:2)
  units <- function(x) sweep(x, 2, scale, "*")
  order <- sample(100)
  expect_equal(target(d$src, d$labels, d$tgt + 100), out, tolerance = 1e-6)
  expect_equal(target(units(d$src), d$labels, units(d$tgt)), units(out), tolerance = 1e-6)
  expect_equal(target(d$src, d$labels, d$tgt[order, ]), out[order, ], tolerance = 1e-6)
  names <- c("right", "left")[d$labels]
  expect_equal(target(d$src, names, d$tgt), out, tolerance = 1e-6)
  fit <- domain_adaptation_lsc(d$src, factor(names, c("right", "left", "unused")), d$tgt)
  expect_equal(fit$target_data, out, tolerance = 1e-6)
  expect_identical(as.character(fit$classes), c("right", "left"))
})

test_that("LSC handles few, identical and constant values", {
  d <- lsc_domains(c(80, 20))
  for (rows in 1:3) {
    fit <- domain_adaptation_lsc(d$src, d$labels, d$tgt[seq_len(rows), , drop = FALSE])
    expect_identical(dim(fit$target_data), c(rows, 6L))
    expect_true(all(is.finite(fit$target_data)))
  }
  fit <- domain_adaptation_lsc(d$src, d$labels, d$tgt[rep(1, 10), ])
  expect_lt(max(abs(fit$target_data)), 1e-12)
  expect_equal(fit$target_priors, c(0.5, 0.5))

  d$src[, 6] <- d$tgt[, 6] <- 7
  expect_true(all(is.finite(domain_adaptation_lsc(d$src, d$labels, d$tgt)$target_data)))
  fit <- domain_adaptation_lsc(d$src[, 1, drop = FALSE], rep(1:3, 40), d$tgt[, 1, drop = FALSE])
  expect_true(all(is.finite(fit$target_data)))
})

test_that("LSC rejects unusable input", {
  d <- lsc_domains(c(80, 20))
  expect_error(domain_adaptation_lsc(d$src, rep(1, 120), d$tgt), "two classes")
  expect_error(domain_adaptation_lsc(d$src, d$labels[-1], d$tgt), "source_labels")
  expect_error(domain_adaptation_lsc(d$src, c(NA, d$labels[-1]), d$tgt), "source_labels")
  expect_error(domain_adaptation_lsc(d$src, rep(1:2, c(118, 2)), d$tgt), "three source trials")
  expect_error(domain_adaptation_lsc(d$src, d$labels, d$tgt, prior_strength = 0), "prior_strength")
  expect_error(domain_adaptation_lsc(d$src, d$labels, d$tgt * NA), "finite")
  expect_error(domain_adaptation_lsc(d$src, d$labels, d$tgt[, 1, drop = FALSE]), "features")
})

test_that("domain_adaptation passes the LSC controls through", {
  d <- lsc_domains(c(80, 20))
  expect_identical(domain_adaptation(d$src, d$tgt, "lsc", list(source_labels = d$labels)),
                   domain_adaptation_lsc(d$src, d$labels, d$tgt))
  expect_identical(
    domain_adaptation(d$src, d$tgt, "lsc", list(source_labels = d$labels, prior_strength = 40,
                                                maxit = 50, tol = 1e-4)),
    domain_adaptation_lsc(d$src, d$labels, d$tgt, prior_strength = 40, maxit = 50, tol = 1e-4))
  expect_error(domain_adaptation(d$src, d$tgt, "lsc"), "source_labels")
})
