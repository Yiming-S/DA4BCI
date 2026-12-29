#' Label-Shift Centering (LSC)
#'
#' @description
#' Removes the mean of each domain, corrected for different class proportions.
#'
#' @details
#' Subtracting the target mean also removes part of the class difference when
#' the target has more trials of one class than the source. LSC estimates the
#' target class proportions without target labels, by fitting a Gaussian mixture
#' to the target trials along the directions that separate the source classes.
#' The class means of the mixture keep the arrangement of the source, up to a
#' common shift and a common scale. Only the share of the target mean that the
#' class proportions do not explain is then removed.
#'
#' Both outputs are translations of the inputs. With two classes, a linear
#' classifier changes its threshold and not the ranking of the target trials.
#'
#' The proportions can only be estimated when the classes are well separated.
#' Otherwise they stay near those of the source, and the result is close to
#' ordinary centering.
#'
#' @param source_data Numeric matrix or data frame with one trial per row.
#' @param source_labels Vector or factor with one nonmissing label per source
#'   row and at least three trials per class.
#' @param target_data Numeric matrix or data frame with the features of
#'   \code{source_data} in the same order.
#' @param prior_strength Weight, in trials, of the assumption that the target has
#'   the class proportions of the source. Large values give ordinary centering.
#' @param maxit Iteration limit for each of the starting points.
#' @param tol Stop when the log-likelihood per target trial changes by less.
#'
#' @return A list with:
#' \describe{
#'   \item{\code{weighted_source_data}}{The source minus its mean.}
#'   \item{\code{target_data}}{The target minus its estimated shift.}
#'   \item{\code{classes}}{The sorted class labels.}
#'   \item{\code{target_priors}}{The estimated target class proportions, in the
#'     order of \code{classes}.}
#'   \item{\code{converged}}{Whether the mixture fit converged.}
#' }
#'
#' @seealso \code{\link{label_shift_em}} corrects classifier posteriors for
#'   different class proportions.
#'
#' @examples
#' set.seed(1)
#' labels <- rep(1:2, each = 50)
#' truth <- rep(1:2, c(80, 20))
#' src <- matrix(rnorm(400), 100) + 4 * (labels == 2)
#' tgt <- matrix(rnorm(400), 100) + 4 * (truth == 2) + 3
#' fit <- domain_adaptation_lsc(src, labels, tgt)
#' fit$target_priors
#' # The features shift by 3. The domain means differ by only 1.8 on average,
#' # because the target has fewer trials of class 2.
#' colMeans(tgt - fit$target_data) - colMeans(src)
#'
#' @export
domain_adaptation_lsc <- function(source_data, source_labels, target_data,
                                  prior_strength = 10, maxit = 500, tol = 1e-6) {
  source_data <- as.matrix(source_data)
  target_data <- as.matrix(target_data)
  if (!is.numeric(source_data) || !is.numeric(target_data) ||
      ncol(source_data) != ncol(target_data))
    stop("Provide numeric matrices with the same number of features.")
  if (length(source_labels) != nrow(source_data) || anyNA(source_labels))
    stop("source_labels must have one nonmissing label per source row")
  if (!all(is.finite(source_data)) || !all(is.finite(target_data)))
    stop("source_data and target_data must be finite")
  if (!isTRUE(prior_strength > 0 && is.finite(prior_strength)))
    stop("prior_strength must be positive and finite")
  classes <- sort(unique(source_labels))
  y <- match(source_labels, classes)
  size <- length(classes)
  counts <- tabulate(y, size)
  if (size < 2) stop("source_labels must contain at least two classes")
  if (min(counts) < 3) stop("LSC needs at least three source trials per class")

  priors <- counts / length(y)
  mean_s <- colMeans(source_data)
  mean_t <- colMeans(target_data)
  result <- list(
    weighted_source_data = sweep(source_data, 2L, mean_s),
    target_data = sweep(target_data, 2L, mean_t),
    classes = classes, target_priors = priors, converged = TRUE)

  class_means <- function(x, y) unname(rowsum(x, y)) / tabulate(y, size)
  within <- source_data - class_means(source_data, y)[y, , drop = FALSE]
  scale <- sqrt(colMeans(within^2))
  scale[scale <= 1e-12 * apply(abs(source_data), 2L, max)] <- 1
  a <- unname(sweep(result$weighted_source_data, 2L, scale, "/"))
  b <- unname(sweep(result$target_data, 2L, scale, "/"))

  # Shrinkage LDA directions, one column per class after the first.
  directions <- function(x, y, means) {
    covariance <- LW_covariance(x - means[y, , drop = FALSE])
    diag(covariance) <- diag(covariance) + 1e-6 * mean(diag(covariance))
    solve(covariance, t(means[-1L, , drop = FALSE]) - means[1L, ])
  }

  # Coordinates in which the source classes have about identity covariance.
  means <- class_means(a, y)
  w <- directions(a, y, means)
  e <- eigen(crossprod(t(means[-1L, , drop = FALSE]) - means[1L, ], w), symmetric = TRUE)
  keep <- e$values > 1e-8 * max(e$values, 0)
  if (!any(keep)) return(result)
  q <- sweep(e$vectors[, keep, drop = FALSE], 2L, sqrt(e$values[keep]), "/")

  # Fitted trials exaggerate the class difference, so measure it on held-out ones.
  fold <- (stats::ave(y, y, FUN = seq_along) - 1L) %% min(5L, counts)
  held_out <- matrix(0, length(y), ncol(q))
  for (f in unique(fold)) {
    test <- fold == f
    x <- a[!test, , drop = FALSE]
    held_out[test, ] <- sweep(a[test, , drop = FALSE], 2L, colMeans(x)) %*%
      directions(x, y[!test], class_means(x, y[!test])) %*% q
  }
  fitted <- means %*% w %*% q
  observed <- class_means(held_out, y)
  residual <- held_out - observed[y, , drop = FALSE]
  covariance <- crossprod(residual) / nrow(residual)
  centered <- sweep(observed, 2L, colSums(priors * observed))
  shrink <- sum(priors * fitted * centered) / sum(priors * fitted^2)
  shrink <- min(max(shrink, 0), 1)

  z <- b %*% w %*% q
  total <- crossprod(z) / nrow(z)
  if (shrink == 0 || min(eigen(total, symmetric = TRUE, only.values = TRUE)$values) <=
      1e-10 * sum(diag(covariance)))
    return(result)
  whiten <- backsolve(chol(total), diag(ncol(q)))
  starts <- c(list(priors), lapply(seq_len(size), function(k)
    ifelse(seq_len(size) == k, 0.8, 0.2 / (size - 1))))
  fits <- lapply(starts, function(start) .fit_shift_mixture(
    z %*% whiten, shrink * fitted %*% whiten,
    .floor_eigenvalues(crossprod(whiten, covariance %*% whiten)),
    priors, start, prior_strength, maxit, tol))
  best <- fits[[which.max(vapply(fits, `[[`, numeric(1), "value"))]]

  # The target mean is the common shift plus the class means weighted by the
  # priors. Give the second part back, so that only the shift is removed.
  back <- best$scale * shrink * colSums(best$priors * means) * scale
  result$target_data <- sweep(result$target_data, 2L, back, "+")
  result$target_priors <- best$priors
  result$converged <- best$converged
  result
}


.floor_eigenvalues <- function(x, floor = 1e-3) {
  e <- eigen((x + t(x)) / 2, symmetric = TRUE)
  e$vectors %*% (pmax(e$values, floor) * t(e$vectors))
}


# EM for the mixture sum_k prior_k N(b + scale * means_k, covariance) with
# 0 <= scale <= 1. z has zero mean and unit covariance, and the class proportions
# have a Dirichlet prior around priors.
.fit_shift_mixture <- function(z, means, covariance, priors, start, strength, maxit, tol) {
  n <- nrow(z)
  current <- start
  scale <- 1
  last <- -Inf
  offset <- colSums(current * means)
  deviations <- function() lapply(seq_along(priors), function(k)
    sweep(z, 2L, scale * means[k, ] - offset))
  converged <- FALSE
  for (iteration in seq_len(maxit)) {
    precision <- solve(covariance)
    logp <- vapply(deviations(), function(d) rowSums((d %*% precision) * d), numeric(n))
    logp <- sweep(-0.5 * matrix(logp, n), 2L, log(current), "+") -
      0.5 * as.numeric(determinant(covariance)$modulus)
    top <- apply(logp, 1L, max)
    total <- top + log(rowSums(exp(logp - top)))
    value <- sum(total) + strength * sum(priors * log(current / priors))
    if (abs(value - last) < tol * n) {
      converged <- TRUE
      break
    }
    last <- value

    member <- exp(logp - total)
    share <- colMeans(member)
    current <- (n * share + strength * priors) / (n + strength)
    spread <- sweep(means, 2L, colSums(share * means))
    weighted <- spread %*% precision
    between <- sum(share * rowSums(weighted * spread))
    scale <- 1
    if (between > 1e-12)
      scale <- min(max(sum(crossprod(member, z) / n * weighted) / between, 0), 1)
    offset <- scale * colSums(share * means)
    parts <- Map(function(d, k) crossprod(d, member[, k] * d), deviations(), seq_along(priors))
    covariance <- .floor_eigenvalues(Reduce(`+`, parts) / n)
  }
  list(value = value, priors = current, scale = scale, converged = converged)
}
