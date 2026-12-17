test_that("SA uses sample standard deviations for both domains", {
  set.seed(57)
  x <- matrix(rnorm(17 * 4), 17)
  y <- matrix(rnorm(11 * 4) + 0.7, 11)
  fit <- domain_adaptation_sa(x, y, k = 4)
  expect_equal(tcrossprod(fit$weighted_source_data), tcrossprod(scale(x)))
  expect_equal(tcrossprod(fit$target_data), tcrossprod(scale(y)))
})

test_that("TCA solves the original generalized eigenproblem", {
  set.seed(57)
  x <- matrix(rnorm(17 * 4), 17)
  y <- matrix(rnorm(11 * 4) + 0.7, 11)
  both <- rbind(x, y)
  n <- nrow(both)
  K <- rbf_kernel(both, both, 2)
  H <- diag(n) - 1 / n
  d <- c(rep(1 / nrow(x), nrow(x)), rep(-1 / nrow(y), nrow(y)))
  A <- 0.01 * diag(n) + tcrossprod(K %*% d)
  B <- K %*% H %*% K
  W <- domain_adaptation_tca(x, y, k = 3, sigma = 2, mu = 0.01)$eigenvalue
  vals <- sort(Re(eigen(solve(A, B), only.values = TRUE)$values),
               decreasing = TRUE)[1:3]
  expect_equal(crossprod(W, B %*% W), diag(3), tolerance = 1e-10)
  expect_equal(B %*% W, A %*% W %*% diag(vals), tolerance = 1e-10)
})

test_that("MIDA optimizes both orthogonal projection objectives", {
  set.seed(57)
  x <- matrix(rnorm(17 * 4), 17)
  y <- matrix(rnorm(11 * 4) + 0.7, 11)
  labels <- c(rep(0, nrow(x)), rep(1, nrow(y)))
  augmented <- cbind(rbind(x, y), labels)
  K <- rbf_kernel(augmented, augmented, 2)
  H <- diag(length(labels)) - 1 / length(labels)
  D <- outer(labels, labels, "==") * 1
  for (maximize in c(FALSE, TRUE)) {
    direction <- if (maximize) 1 else -1
    objective <- K %*% (0.1 * H + direction * H %*% D %*% H) %*% K
    W <- domain_adaptation_mida(x, y, k = 3, sigma = 2, max = maximize)$eigenvalue
    vals <- eigen(objective, symmetric = TRUE, only.values = TRUE)$values[1:3]
    expect_equal(crossprod(W), diag(3), tolerance = 1e-10)
    expect_equal(objective %*% W, W %*% diag(vals), tolerance = 1e-10)
  }
})

test_that("M3D keeps a single component as a matrix and checks label count", {
  set.seed(57)
  x <- matrix(rnorm(17 * 4), 17)
  y <- matrix(rnorm(11 * 4) + 0.7, 11)
  labels <- seq_len(nrow(x)) %% 2
  fit <- domain_adaptation_m3d(x, labels, y, stage1 = list(method = "tca", control = list(k = 1)))
  expect_equal(dim(fit$weighted_source_data), c(nrow(x), 1))
  expect_equal(dim(fit$target_data), c(nrow(y), 1))
  expect_error(domain_adaptation_m3d(x, labels[1:3], y), "source_labels")
})
