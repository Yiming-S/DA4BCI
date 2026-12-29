# test-recentering.R
# Tests for online recentering

run_trials <- function(xs, ...) {
  state <- recenter_init(...)
  steps <- lapply(xs, function(x) {
    step <- recenter_update(state, x)
    state <<- step$state
    step
  })
  list(state = state, steps = steps)
}

rows <- function(x) lapply(seq_len(nrow(x)), function(i) x[i, ])

covariances <- function(n, p = 4, seed = 1, mix = diag(p)) {
  set.seed(seed)
  lapply(seq_len(n), function(i) tcrossprod(mix %*% matrix(rnorm(p * 60), p)) / 60)
}

test_that("the reference of feature vectors is the running mean", {
  set.seed(1)
  x <- matrix(rnorm(150, mean = 3), 30, 5, dimnames = list(NULL, letters[1:5]))
  run <- run_trials(rows(x))
  for (i in 1:30) {
    expect_equal(run$steps[[i]]$output, x[i, ] - colMeans(x[seq_len(i), , drop = FALSE]))
    expect_null(run$steps[[i]]$transform)
  }
  expect_named(run$steps[[1]], c("state", "output", "transform"))
  expect_equal(run$state$reference, colMeans(x))
  expect_equal(run$state$count, 30)
})

test_that("the starting reference counts as weight trials", {
  set.seed(2)
  x <- matrix(rnorm(36), 12, 3)
  run <- run_trials(rows(x), reference = 1:3, weight = 4)
  expect_equal(run$state$reference, (4 * 1:3 + colSums(x)) / 16)
})

test_that("a rate follows a jump", {
  last <- function(...) run_trials(c(rep(0, 100), rep(1, 40)), ...)$steps[[140]]$output
  expect_lt(abs(last(rate = 0.1)), 0.02)
  expect_gt(abs(last()), 0.5)
})

test_that("covariance references move along the geodesic", {
  covs <- covariances(8)
  run <- run_trials(covs)
  ref <- covs[[1]]
  for (i in 1:8) {
    if (i > 1) ref <- DA4BCI:::exp_map(ref, DA4BCI:::log_map(ref, covs[[i]]) / i)
    w <- run$steps[[i]]$transform
    expect_equal(w %*% ref %*% w, diag(4))
    expect_equal(run$steps[[i]]$output, w %*% covs[[i]] %*% w)
  }
  expect_equal(run$state$reference, ref)
})

test_that("online recentering ends near the Riemannian mean", {
  covs <- covariances(200, mix = diag(1:4))
  batch <- DA4BCI:::riemannian_mean(covs)
  gap <- DA4BCI:::log_map(batch, run_trials(covs)$state$reference)
  expect_lt(norm(gap, "F"), 0.05 * norm(batch, "F"))
})

test_that("the euclid metric is online Euclidean alignment", {
  set.seed(3)
  trials <- replicate(20, matrix(rnorm(150), 3, 50), simplify = FALSE)
  covs <- lapply(trials, function(x) tcrossprod(x) / 49)
  run <- run_trials(covs, metric = "euclid")
  expect_equal(run$state$reference, Reduce(`+`, covs) / 20)
  expect_equal(run$steps[[20]]$transform %*% trials[[20]], euclidean_alignment(trials)[[20]])
})

test_that("recentering removes a mixing difference between channels", {
  set.seed(4)
  mix <- matrix(rnorm(16), 4)
  covs <- covariances(15)
  values <- function(xs) lapply(run_trials(xs)$steps, function(s) eigen(s$output, TRUE)$values)
  expect_equal(values(covs), values(lapply(covs, function(x) mix %*% x %*% t(mix))),
               tolerance = 1e-6)
})

test_that("recentering does not depend on the unit", {
  covs <- covariances(10)
  outputs <- function(unit) lapply(run_trials(lapply(covs, `*`, unit))$steps, `[[`, "output")
  expect_equal(outputs(1e-12), outputs(1), tolerance = 1e-8)
  expect_equal(outputs(1e12), outputs(1), tolerance = 1e-8)
})

test_that("recentering rejects unusable input", {
  expect_error(recenter_init(weight = 2), "reference")
  expect_error(recenter_init(reference = c(0, 0), weight = 0), "weight")
  expect_error(recenter_init(rate = 1.5), "rate")
  expect_error(recenter_init(metric = "other"), "should be one of")
  expect_error(recenter_init(reference = -diag(2)), "positive definite")

  state <- recenter_init(reference = c(0, 0, 0))
  expect_error(recenter_update(state, rep(1, 4)), "reference")
  expect_error(recenter_update(state, diag(3)), "reference")
  expect_error(recenter_update(state, c(1, NA, 0)), "finite")
  expect_error(recenter_update(state, matrix(1, 2, 3)), "square")
  expect_error(recenter_update(state, letters[1:3]), "numeric")
  expect_error(recenter_update(recenter_init(), matrix(1, 2, 2)), "positive definite")
  expect_error(recenter_update(recenter_init(), matrix(c(1, 0, 2, 1), 2)), "symmetric")
})
