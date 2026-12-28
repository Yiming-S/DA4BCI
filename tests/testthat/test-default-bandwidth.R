# test-default-bandwidth.R
# The default kernel bandwidth follows the scale of the input features.

bandwidth_domains <- function(n = 150, p = 14) {
  # Two classes, with a mean shift and feature gains in the target.
  mix <- matrix(rnorm(p * p), p, p)
  centre <- rnorm(p)
  centre <- 2 * centre / sqrt(sum(centre^2))
  draw <- function() {
    label <- sample(c(-1, 1), n, replace = TRUE)
    list(x = (matrix(rnorm(n * p), n, p) + outer(label, centre)) %*% mix, label = label)
  }
  source <- draw()
  target <- draw()
  y <- sweep(sweep(target$x, 2, exp(0.3 * rnorm(p)), "*"), 2, rnorm(p), "+")
  list(x = source$x, labels = source$label, y = y, truth = target$label)
}

bandwidth_pair <- function(fit) rbind(fit$weighted_source_data, fit$target_data)

# Controls for a call that leaves out sigma or sets it.
bandwidth_control <- function(method, labels, kernel = NULL) {
  if (method != "m3d") return(as.list(kernel))
  control <- list(source_labels = labels)
  if (!is.null(kernel)) control$stage1 <- list(method = "tca", control = kernel)
  control
}

test_that("the default bandwidth is the input median distance", {
  set.seed(1)
  d <- bandwidth_domains()
  sigma <- sigma_med(d$x, d$y)
  for (method in c("tca", "mida", "m3d")) {
    run <- function(kernel = NULL) {
      bandwidth_pair(domain_adaptation(d$x, d$y, method = method,
                                       control = bandwidth_control(method, d$labels, kernel)))
    }
    default <- run()
    expect_equal(run(list(sigma = NULL)), default, tolerance = 1e-12)
    expect_equal(run(list(sigma = sigma)), default, tolerance = 1e-12)
    expect_gt(max(abs(run(list(sigma = 1)) - default)), 1e-3)
  }
})

test_that("the defaults keep class information", {
  set.seed(2)
  score <- function(method, p) {
    d <- bandwidth_domains(p = p)
    fit <- domain_adaptation(d$x, d$y, method = method,
                             control = bandwidth_control(method, d$labels))
    up <- fit$weighted_source_data[d$labels == 1, , drop = FALSE]
    down <- fit$weighted_source_data[d$labels == -1, , drop = FALSE]
    pooled <- cov(up) + cov(down)
    pooled <- pooled + diag(1e-8 * mean(diag(pooled)), ncol(pooled))
    weight <- solve(pooled, colMeans(up) - colMeans(down))
    middle <- (colMeans(up) + colMeans(down)) / 2
    mean(sign(sweep(fit$target_data, 2, middle) %*% weight) == d$truth)
  }
  # A fixed bandwidth of 1 stays near 0.5.
  for (method in c("tca", "mida", "m3d")) {
    expect_gt(mean(replicate(5, score(method, 14))), 0.8)
  }
  # With 50 features, the first stage of M3D keeps more than 10 components.
  expect_gt(mean(replicate(5, score("m3d", 50))), 0.8)
})

test_that("the default bandwidth does not depend on the units", {
  set.seed(3)
  d <- bandwidth_domains()
  for (method in c("tca", "m3d")) {
    control <- bandwidth_control(method, d$labels)
    original <- bandwidth_pair(domain_adaptation(d$x, d$y, method = method, control = control))
    for (scale in c(1e-6, 1e3)) {
      fit <- domain_adaptation(scale * d$x, scale * d$y, method = method, control = control)
      expect_equal(bandwidth_pair(fit), original, tolerance = 1e-6)
    }
  }
})

test_that("an undefined default bandwidth asks for sigma", {
  same <- matrix(0.1, 6, 3)
  for (method in c("tca", "mida")) {
    expect_error(domain_adaptation(same, same, method = method), "sigma")
    expect_error(suppressWarnings(domain_adaptation(matrix(0, 1, 3), matrix(1, 1, 3),
                                                    method = method)), "sigma")
  }
})
