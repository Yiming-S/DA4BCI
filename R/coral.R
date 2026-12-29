
#' Correlation Alignment (CORAL)
#'
#' @description
#' The `domain_adaptation_coral` function aligns the covariance structure of
#' source and target data by first "whitening" the source data, then "re-coloring"
#' it using the target covariance matrix. This unsupervised procedure helps reduce
#' domain shifts by matching second-order statistics (covariances) of the two datasets.
#'
#' @details
#' Centered source rows are multiplied by \eqn{C_s^{-1/2} C_t^{1/2}}, where both
#' roots are symmetric, and the target mean is added. The map is the identity
#' when the two covariances agree.
#'
#' @param source_data A numeric matrix representing the source domain, where rows
#'   correspond to observations and columns to features.
#' @param target_data A numeric matrix representing the target domain, with the
#'   same number of columns as \code{source_data}.
#' @param lambda A small positive scalar added to the diagonal of both source and
#'   target covariance matrices to stabilize their inverses in high-dimensional
#'   or limited-sample cases. With \code{NULL}, the default, use 1e-5, multiplied
#'   by the mean variance of the domain when this is below 1. A number is used
#'   as given.
#' @param center If \code{TRUE}, map the centered source and add the target mean.
#'   With \code{FALSE} the map also multiplies the source mean, which can move
#'   the domains further apart. \code{FALSE} was the behavior up to version 0.2.0.
#'
#' @return A list containing:
#' \describe{
#'   \item{\code{weighted_source_data}}{Source features whitened and recolored
#'   using the regularized covariances. With positive \code{lambda}, the
#'   sample covariance can differ from the target sample covariance.}
#'   \item{\code{target_data}}{The original target data, returned for convenience.}
#' }
#'
#' @references
#' Sun, Feng and Saenko (2017). Correlation Alignment for Unsupervised Domain Adaptation. \doi{10.1007/978-3-319-58347-1_8}.
#'
#' @examples
#' set.seed(123)
#' src <- matrix(rnorm(120), 24, 5)
#' tgt <- matrix(rnorm(90, sd = 2), 18, 5)
#' fit <- domain_adaptation_coral(src, tgt)
#' dim(fit$weighted_source_data)
#' dim(fit$target_data)
#'
#' @export
domain_adaptation_coral <- function(source_data, target_data, lambda = NULL,
                                    center = TRUE) {

  regularized_cov <- function(x) {
    C <- cov(x)
    eps <- if (is.null(lambda)) 1e-5 else lambda
    C <- C + diag(if (is.null(lambda)) eps * .unit_scale(C) else eps, ncol(x))
    C + diag(eps * diag(C), ncol(x))
  }

  cov_source <- regularized_cov(source_data)
  cov_target <- regularized_cov(target_data)

  spd_power <- function(C, power) {
    # Invert only directions above roundoff, as a pseudoinverse does.
    e <- eigen(C, symmetric = TRUE)
    keep <- e$values > ncol(C) * .Machine$double.eps * max(e$values)
    V <- e$vectors[, keep, drop = FALSE]
    out <- V %*% (e$values[keep]^power * t(V))
    dimnames(out) <- dimnames(C)
    out
  }

  # Any whitening factor matches the covariances, including factors that
  # rotate the classes. The symmetric roots of Sun et al. (2016) leave the
  # source unchanged when the domains agree and ignore the column order.
  M <- spd_power(cov_source, -0.5) %*% spd_power(cov_target, 0.5)
  source_data_aligned <- if (center) {
    centered <- sweep(source_data, 2, colMeans(source_data))
    sweep(centered %*% M, 2, colMeans(target_data), "+")
  } else {
    source_data %*% M
  }

  list(
    weighted_source_data = source_data_aligned,
    target_data = target_data
  )
}
