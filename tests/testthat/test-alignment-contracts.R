# Shared with test_alignment_contracts.py. The domains have distinct means,
# noncommuting covariance matrices, and more than 400 observations together.
alignment_domains <- function() {
  i <- as.double(seq_len(489))
  a <- ((11 * i) %% 31 - 15) / 9
  b <- ((i^2 + 5 * i) %% 37 - 18) / 7
  z <- ((i^3 + i) %% 41 - 20) / 10
  list(
    x = cbind(2 * a, 1.5 * a + b, 0.7 * b + z)[1:251, ],
    y = cbind(a + 0.5 * b + 0.6, b + 0.8, -1.7 * b + 2 * z - 0.2)[252:489, ]
  )
}

test_that("PT transports noncommuting shrinkage covariances and aligns means", {
  data <- alignment_domains()
  x <- data$x
  y <- data$y
  xc <- sweep(x, 2, colMeans(x))
  cs <- LW_covariance(xc)
  ct <- LW_covariance(sweep(y, 2, colMeans(y)))
  expect_gt(norm(cs %*% ct - ct %*% cs, "F"), 1)

  fit <- domain_adaptation_pt(x, y)
  m <- fit$transformation_matrix
  expect_equal(t(m) %*% cs %*% m, ct, tolerance = 1e-10)
  expect_equal(t(m) %*% t(m), ct %*% solve(cs), tolerance = 1e-10)
  expect_equal(fit$weighted_source_data, sweep(xc %*% m, 2, colMeans(y), "+"))
  expect_equal(colMeans(fit$weighted_source_data), colMeans(y), tolerance = 1e-10)
  expect_identical(fit$target_data, y)
})

test_that("RD reports the regularized covariance of the rotated observations", {
  data <- alignment_domains()
  ridge <- 0.025
  fit <- domain_adaptation_riemannian(data$x, data$y, ridge = ridge)
  rotation <- fit$rotation_matrix
  p <- ncol(data$x)
  expect_equal(crossprod(rotation), diag(p), tolerance = 1e-10)
  expect_equal(fit$weighted_source_data, data$x %*% rotation)
  actual <- cov(fit$weighted_source_data) + diag(ridge, p)
  expect_equal(fit$cov_source_aligned, actual, tolerance = 1e-10)
})

test_that("CORAL dispatch forwards nondefault lambda", {
  data <- alignment_domains()
  direct <- domain_adaptation_coral(data$x, data$y, lambda = 0.8)
  default <- domain_adaptation_coral(data$x, data$y)
  expect_gt(max(abs(direct$weighted_source_data - default$weighted_source_data)), 0.01)
  fit <- domain_adaptation(data$x, data$y, method = "coral", control = list(lambda = 0.8))
  expect_equal(fit$weighted_source_data, direct$weighted_source_data)
})

test_that("evaluate_shift reports MMD with unit bandwidth before and after adaptation", {
  data <- alignment_domains()
  x <- data$x[1:19, ]
  y <- data$y[1:15, ]
  fit <- domain_adaptation_coral(x, y)
  aligned <- fit$weighted_source_data
  shift <- evaluate_shift(x, y, aligned, fit$target_data)
  for (stage in c("Before", "After")) {
    source <- if (stage == "Before") x else aligned
    mmd2 <- compute_mmd(source, y, sigma = 1)
    metrics <- distanceSummary(source, y, sigma = 1, include = c("MMD", "MMD2"))
    expect_equal(metrics$MMD2, mmd2, tolerance = 1e-10)
    expect_equal(metrics$MMD, sqrt(max(0, mmd2)), tolerance = 1e-10)
    expect_equal(shift[[stage]][shift$Metric == "MMD"], metrics$MMD, tolerance = 1e-10)
  }
})

test_that("seeded bandwidth and PAD agree across languages and preserve the RNG", {
  data <- alignment_domains()
  x <- data$x
  y <- data$y
  set.seed(513)
  state <- .Random.seed
  sigma <- sigma_med(x, y, seed = 17)
  pad <- proxy_a_distance(x, y, seed = 17)
  metrics <- distanceSummary(x, y, include = c("PAD", "MMD2"), pad_seed = 17)
  expect_identical(sigma_med(x, y, seed = 17), sigma)
  expect_identical(proxy_a_distance(x, y, seed = 17), pad)
  expect_equal(sigma, 4.621262219295589, tolerance = 1e-10)
  expect_equal(sigma_med(x, y), 4.665179818999008, tolerance = 1e-10)
  expect_equal(pad$err, 205 / 489)
  expect_equal(pad$pad, 2 * (1 - 2 * pad$err))
  expect_equal(proxy_a_distance(x, y)$err, 207 / 489)
  expect_equal(metrics$PAD, pad$pad)
  expect_equal(metrics$MMD2, compute_mmd(x, y, sigma_med(x, y, seed = 0)), tolerance = 1e-10)
  expect_identical(.Random.seed, state)
})

test_that("uniform transport uses exact masses for unequal sample counts", {
  x <- matrix(c(0, 10, 20), ncol = 1)
  y <- matrix(c(0, 10), ncol = 1)
  expect_equal(compute_wasserstein(x, y), 5, tolerance = 1e-13)
  expect_true(is.finite(compute_mahalanobis(x, y)))
})

test_that("principal angles retain small nonzero rotations", {
  a <- -3:3
  x <- cbind(a, a * 0)
  y <- cbind(a, a * 1e-10)
  expect_lt(abs(compute_geodesic(x, y, d = 1) - 1e-10), 1e-14)
})

test_that("automatic OT scales with cost and honors explicit regularization", {
  set.seed(18)
  x <- matrix(rnorm(35 * 3), 35)
  y <- matrix(rnorm(27 * 3), 27)
  a <- domain_adaptation(x, y, "ot")
  b <- domain_adaptation_ot(10 * x, 10 * y)
  expect_true(a$converged && b$converged)
  expect_equal(b$epsilon, a$epsilon * 100)
  expect_equal(b$ot_plan, a$ot_plan, tolerance = 1e-12)
  fixed <- domain_adaptation_ot(x, y, eps = a$epsilon)
  expect_equal(a$ot_plan, fixed$ot_plan, tolerance = 1e-12)
  expect_error(domain_adaptation_ot(x, y, maxit = 0), "maxit")
  expect_false(domain_adaptation_ot(x, y, eps = 0.05, maxit = 1)$converged)
})

test_that("M3D zeroes null components without dropping columns", {
  set.seed(32)
  x <- matrix(rnorm(40 * 3), 40)
  y <- matrix(rnorm(30 * 3), 30)
  a <- domain_adaptation_m3d(x, seq_len(40) %% 2, y,
    stage1 = list(method = "tca", control = list(k = 3, sigma = 3)),
    stage2 = list(method = "sa", control = list(k = 3, dim_subspace = 9)))
  z <- rbind(a$weighted_source_data, a$target_data)
  expect_equal(dim(z), c(70, 9))
  expect_true(all(z[, 7:9] == 0))
})
