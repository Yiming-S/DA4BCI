test_that("small off-diagonal distances retain real displacements", {
  x <- rbind(c(1e8, -1e8), c(3, 4))
  y <- x[2:1, ]
  y[, 1] <- y[, 1] + c(1e-12, 1e-5)
  d <- compute_distance_matrix(x, y)
  expect_equal(d[1, 2], abs(x[1, 1] - y[2, 1]), tolerance = 0)
  expect_equal(d[2, 1], abs(x[2, 1] - y[1, 1]), tolerance = 0)
  expect_true(all(d > 0))
  expect_gt(compute_energy(x[1, , drop = FALSE], y[2, , drop = FALSE]), 0)
  a <- matrix(1, nrow = 73, ncol = 2)
  expect_true(all(compute_distance_matrix(a, a) == 0))
})

test_that("README data give near-zero energy after SA in two or three dimensions", {
  x <- rbind(c(1, 2, 3), c(2, 0, 1), c(3, 2, 0), c(2, 4, 1), c(0, 2, 3), c(1, 1, 4))
  x <- scale(x, scale = FALSE)
  y <- sweep(x, 2, c(2, 0.5, 1.5), "*")
  for (k in c(3, 2)) {
    fit <- domain_adaptation(x, y, "sa", list(k = k))
    a <- fit$weighted_source_data
    b <- fit$target_data
    expect_equal(dim(a), c(6, k))
    expect_equal(dim(b), c(6, k))
    expect_lt(max(abs(a - b)), 1e-12)
    expect_lt(compute_energy(a, b), 1e-7)
  }
})
