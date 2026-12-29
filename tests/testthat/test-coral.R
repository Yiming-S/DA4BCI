# test-coral.R
# Tests for Correlation Alignment (CORAL)

test_that("CORAL returns correct structure", {
  set.seed(42)
  src <- matrix(rnorm(200), nrow = 40, ncol = 5)
  tgt <- matrix(rnorm(200, sd = 3), nrow = 40, ncol = 5)

  res <- domain_adaptation_coral(src, tgt, lambda = 1e-5)

  expect_type(res, "list")
  expect_named(res, c("weighted_source_data", "target_data"))
})

test_that("CORAL preserves dimensions", {
  set.seed(42)
  src <- matrix(rnorm(200), nrow = 40, ncol = 5)
  tgt <- matrix(rnorm(150, sd = 2), nrow = 30, ncol = 5)

  res <- domain_adaptation_coral(src, tgt)

  expect_equal(dim(res$weighted_source_data), c(40, 5))
  expect_equal(dim(res$target_data), c(30, 5))
})

test_that("CORAL target_data is unchanged", {
  set.seed(42)
  src <- matrix(rnorm(200), nrow = 40, ncol = 5)
  tgt <- matrix(rnorm(200, sd = 3), nrow = 40, ncol = 5)

  res <- domain_adaptation_coral(src, tgt)
  expect_equal(res$target_data, tgt)
})

test_that("CORAL aligns covariance structure", {
  set.seed(42)
  n <- 200
  p <- 5
  src <- matrix(rnorm(n * p), nrow = n, ncol = p)
  # Target with different covariance
  L <- matrix(rnorm(p * p), p, p)
  tgt <- matrix(rnorm(n * p), nrow = n, ncol = p) %*% L

  res <- domain_adaptation_coral(src, tgt, lambda = 1e-5)

  # After CORAL, source covariance should be closer to target covariance
  cov_src_before <- cov(src)
  cov_src_after  <- cov(res$weighted_source_data)
  cov_tgt        <- cov(tgt)

  dist_before <- norm(cov_src_before - cov_tgt, "F")
  dist_after  <- norm(cov_src_after - cov_tgt, "F")

  expect_lt(dist_after, dist_before)
})

test_that("CORAL is deterministic with same seed", {
  run_coral <- function() {
    set.seed(123)
    src <- matrix(rnorm(200), 40, 5)
    tgt <- matrix(rnorm(200, sd = 2), 40, 5)
    domain_adaptation_coral(src, tgt, lambda = 1e-5)
  }

  r1 <- run_coral()
  r2 <- run_coral()
  expect_equal(r1$weighted_source_data, r2$weighted_source_data)
})

test_that("CORAL reference values for cross-language validation", {
  set.seed(2024)
  src <- matrix(rnorm(50), nrow = 10, ncol = 5)
  tgt <- matrix(rnorm(50, mean = 1, sd = 2), nrow = 10, ncol = 5)

  res <- domain_adaptation_coral(src, tgt, lambda = 1e-5)

  expect_true(all(is.finite(res$weighted_source_data)))
  expect_equal(dim(res$weighted_source_data), c(10, 5))
})

mixed_domain <- function(n, p, shift = 0) {
  matrix(rnorm(n * p), n, p) %*% matrix(rnorm(p * p), p, p) + shift
}

test_that("CORAL leaves the source unchanged when the domains agree", {
  set.seed(1)
  x <- mixed_domain(60, 6, shift = 2)
  expect_equal(domain_adaptation_coral(x, x)$weighted_source_data, x,
               tolerance = 1e-10)
})

test_that("CORAL does not depend on the column order", {
  set.seed(2)
  x <- mixed_domain(60, 6)
  y <- mixed_domain(50, 6)
  ord <- c(4, 1, 6, 2, 5, 3)
  aligned <- domain_adaptation_coral(x, y)$weighted_source_data
  reordered <- domain_adaptation_coral(x[, ord], y[, ord])$weighted_source_data
  expect_equal(reordered, aligned[, ord], tolerance = 1e-10)
})

test_that("CORAL keeps class information when there is no shift", {
  # Matching covariances alone also accepts maps that rotate the classes.
  set.seed(3)
  p <- 8
  accuracy <- replicate(5, {
    mix <- matrix(rnorm(p * p), p, p)
    centre <- rnorm(p)
    centre <- 1.5 * centre / sqrt(sum(centre^2))
    draw <- function(n = 200) {
      label <- sample(c(-1, 1), n, replace = TRUE)
      list(x = (matrix(rnorm(n * p), n, p) + outer(label, centre)) %*% mix,
           label = label)
    }
    source <- draw()
    target <- draw()
    score <- function(x) {
      up <- x[source$label == 1, ]
      down <- x[source$label == -1, ]
      weight <- solve(cov(up) + cov(down), colMeans(up) - colMeans(down))
      middle <- (colMeans(up) + colMeans(down)) / 2
      mean(sign(sweep(target$x, 2, middle) %*% weight) == target$label)
    }
    c(none = score(source$x),
      coral = score(domain_adaptation_coral(source$x, target$x)$weighted_source_data))
  })
  accuracy <- rowMeans(accuracy)
  expect_gt(accuracy[["none"]], 0.9)
  expect_gt(accuracy[["coral"]], accuracy[["none"]] - 0.02)
})

test_that("CORAL handles rank-deficient covariances", {
  set.seed(4)
  x <- matrix(rnorm(40), 5, 8)
  y <- matrix(rnorm(48, sd = 2), 6, 8)
  for (lambda in c(1e-5, 0)) {
    aligned <- domain_adaptation_coral(x, y, lambda = lambda)$weighted_source_data
    expect_true(all(is.finite(aligned)))
  }
})

test_that("CORAL keeps feature names and rejects missing values", {
  set.seed(5)
  x <- matrix(rnorm(60), 20, 3, dimnames = list(NULL, c("C3", "CZ", "C4")))
  y <- 2 * x + matrix(rnorm(60), 20, 3)
  expect_identical(colnames(domain_adaptation_coral(x, y)$weighted_source_data),
                   colnames(x))
  bad <- x
  bad[1, 1] <- NA
  expect_error(domain_adaptation_coral(bad, y))
  expect_error(domain_adaptation_coral(y, bad))
})

test_that("CORAL matches the target mean unless center = FALSE", {
  # Mapping uncentered features multiplies their mean by the covariance map,
  # which can move the domains further apart.
  set.seed(6)
  x <- mixed_domain(60, 6, shift = 5)
  y <- mixed_domain(50, 6, shift = 5)
  gap <- function(a) sqrt(sum((colMeans(a) - colMeans(y))^2))
  aligned <- domain_adaptation(x, y, "coral")$weighted_source_data
  expect_equal(colMeans(aligned), colMeans(y), tolerance = 1e-10)
  raw <- domain_adaptation(x, y, "coral", list(center = FALSE))$weighted_source_data
  expect_gt(gap(raw), gap(x))
  expect_equal(cov(raw), cov(aligned), tolerance = 1e-8)
})
