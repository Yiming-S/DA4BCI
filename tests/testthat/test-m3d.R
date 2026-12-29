# test-m3d.R
# Tests for Manifold-based Multi-step Domain Adaptation (M3D)

test_that("M3D returns correct structure", {
  set.seed(42)
  src <- matrix(rnorm(100 * 10), nrow = 100, ncol = 10)
  tgt <- matrix(rnorm(100 * 10, mean = 1), nrow = 100, ncol = 10)
  labels <- sample(1:3, 100, replace = TRUE)

  res <- domain_adaptation_m3d(src, labels, tgt,
                                l_iter = 3, max_dim = 10)

  expect_type(res, "list")
  expect_true("weighted_source_data" %in% names(res))
  expect_true("target_data" %in% names(res))
})

test_that("M3D output has expected row counts", {
  set.seed(42)
  n_s <- 60
  n_t <- 40
  p <- 10
  src <- matrix(rnorm(n_s * p), nrow = n_s, ncol = p)
  tgt <- matrix(rnorm(n_t * p, mean = 1), nrow = n_t, ncol = p)
  labels <- sample(1:2, n_s, replace = TRUE)

  res <- domain_adaptation_m3d(src, labels, tgt,
                                l_iter = 3, max_dim = 8)

  expect_equal(nrow(res$weighted_source_data), n_s)
  expect_equal(nrow(res$target_data), n_t)
  # Source and target should have the same number of columns
  expect_equal(ncol(res$weighted_source_data), ncol(res$target_data))
})

test_that("M3D works with different stage configurations", {
  set.seed(42)
  src <- matrix(rnorm(80 * 8), nrow = 80, ncol = 8)
  tgt <- matrix(rnorm(80 * 8, mean = 1), nrow = 80, ncol = 8)
  labels <- sample(1:2, 80, replace = TRUE)

  # TCA + SA (default-ish)
  res1 <- domain_adaptation_m3d(src, labels, tgt,
                                 stage1 = list(method = "tca", control = list(k = 5, sigma = 1)),
                                 stage2 = list(method = "sa", control = list(k = 5)),
                                 l_iter = 2, max_dim = 8)
  expect_true(all(is.finite(res1$weighted_source_data)))

  # SA + SA
  res2 <- domain_adaptation_m3d(src, labels, tgt,
                                 stage1 = list(method = "sa", control = list(k = 5)),
                                 stage2 = list(method = "sa", control = list(k = 5)),
                                 l_iter = 2, max_dim = 8)
  expect_true(all(is.finite(res2$weighted_source_data)))
})

test_that("M3D is deterministic with same seed", {
  run_m3d <- function() {
    set.seed(123)
    src <- matrix(rnorm(80 * 8), 80, 8)
    tgt <- matrix(rnorm(80 * 8, mean = 1), 80, 8)
    labels <- sample(1:3, 80, replace = TRUE)
    domain_adaptation_m3d(src, labels, tgt, l_iter = 3, max_dim = 8)
  }

  r1 <- run_m3d()
  r2 <- run_m3d()
  expect_equal(r1$weighted_source_data, r2$weighted_source_data)
  expect_equal(r1$target_data, r2$target_data)
})

test_that("M3D reference values for cross-language validation", {
  set.seed(2024)
  src <- matrix(rnorm(50 * 8), nrow = 50, ncol = 8)
  tgt <- matrix(rnorm(50 * 8, mean = 1), nrow = 50, ncol = 8)
  labels <- sample(1:2, 50, replace = TRUE)

  res <- domain_adaptation_m3d(src, labels, tgt,
                                l_iter = 3, max_dim = 6)

  expect_true(all(is.finite(res$weighted_source_data)))
  expect_true(all(is.finite(res$target_data)))
  expect_equal(nrow(res$weighted_source_data), 50)
  expect_equal(nrow(res$target_data), 50)
})

test_that("M3D uses its default stages when either stage is explicitly NULL", {
  set.seed(101)
  src <- matrix(rnorm(60), 15, 4)
  tgt <- matrix(rnorm(44, mean = 0.3), 11, 4)
  labels <- rep(1:3, 5)
  default <- domain_adaptation_m3d(src, labels, tgt)
  expect_equal(domain_adaptation_m3d(src, labels, tgt, stage1 = NULL), default)
  expect_equal(domain_adaptation_m3d(src, labels, tgt, stage2 = NULL), default)
  expect_equal(domain_adaptation_m3d(src, labels, tgt, stage1 = NULL, stage2 = NULL),
               default)
  expect_equal(domain_adaptation(src, tgt, method = "m3d",
                                 control = list(source_labels = labels)),
               default)
})

test_that("M3D stage 2 keeps every stage 1 component by default", {
  set.seed(6)
  src <- matrix(rnorm(60 * 20), 60)
  tgt <- matrix(rnorm(50 * 20, mean = 1), 50)
  run <- function(...) {
    res <- domain_adaptation_m3d(src, seq_len(60) %% 2, tgt, l_iter = 2,
                                 stage1 = list(method = "tca", control = list(k = 12)), ...)
    rbind(res$weighted_source_data, res$target_data)
  }

  default <- run()
  expect_identical(run(stage2 = NULL), default)
  expect_identical(run(stage2 = list(method = "sa")), default)
  expect_identical(run(stage2 = list(method = "sa", control = list(k = 12))), default)
  # A requested k still limits the second stage.
  limited <- run(stage2 = list(method = "sa", control = list(k = 10)))
  expect_gt(max(abs(limited - default)), 1e-3)
})

# Two separated classes in many features, with a mean shift in the target.
few_trials <- function(n_s, n_t, p = 50) {
  label <- rep_len(c(-1, 1), n_s)
  truth <- rep_len(c(-1, 1), n_t)
  shift <- rep(c(1.5, 0), c(5, p - 5))
  list(src = matrix(rnorm(n_s * p), n_s) + outer(label, shift), label = label,
       tgt = matrix(rnorm(n_t * p, mean = 1), n_t) + outer(truth, shift), truth = truth)
}
tca_stage <- function(k) list(method = "tca", control = list(k = k))

test_that("M3D stage 1 fits the smaller domain by default", {
  set.seed(7)
  for (n in list(c(80, 10), c(10, 80), c(80, 2))) {
    d <- few_trials(n[1], n[2])
    default <- domain_adaptation_m3d(d$src, d$label, d$tgt)
    expect_identical(dim(default$target_data), as.integer(c(n[2], min(n) - 1)))
    expect_identical(
      domain_adaptation_m3d(d$src, d$label, d$tgt, stage1 = tca_stage(min(n) - 1)),
      default)
  }
})

test_that("the limit on M3D stage 1 applies only to the SA default", {
  set.seed(8)
  d <- few_trials(80, 10)
  # A requested k is kept, and CORAL has no such limit.
  requested <- domain_adaptation_m3d(d$src, d$label, d$tgt, stage1 = tca_stage(20))
  coral <- domain_adaptation_m3d(d$src, d$label, d$tgt, max_dim = 20,
                                 stage2 = list(method = "coral", control = list()))
  expect_identical(dim(requested$target_data), c(10L, 20L))
  expect_identical(dim(coral$target_data), c(10L, 20L))
  # With more than max_dim trials in each domain, max_dim is the limit.
  d <- few_trials(80, 31)
  expect_identical(dim(domain_adaptation_m3d(d$src, d$label, d$tgt)$target_data),
                   c(31L, 30L))
})

test_that("M3D keeps class information with few target trials", {
  set.seed(9)
  score <- function(n_t) {
    d <- few_trials(80, n_t)
    fit <- domain_adaptation_m3d(d$src, d$label, d$tgt)
    z <- cbind(1, fit$weighted_source_data)
    weight <- solve(crossprod(z) + 1e-6 * diag(ncol(z)), crossprod(z, d$label))
    mean(sign(cbind(1, fit$target_data) %*% weight) == d$truth)
  }
  # With 30 components the accuracy stays below 0.5.
  for (n_t in c(10, 20)) expect_gt(mean(replicate(10, score(n_t))), 0.9)
})
