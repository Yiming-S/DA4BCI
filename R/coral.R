
#' Correlation Alignment (CORAL)
#'
#' @description
#' The `domain_adaptation_coral` function aligns the covariance structure of
#' source and target data by first "whitening" the source data, then "re-coloring"
#' it using the target covariance matrix. This unsupervised procedure helps reduce
#' domain shifts by matching second-order statistics (covariances) of the two datasets.
#'
#' @param source_data A numeric matrix representing the source domain, where rows
#'   correspond to observations and columns to features.
#' @param target_data A numeric matrix representing the target domain, with the
#'   same number of columns as \code{source_data}.
#' @param lambda A small positive scalar (default = 1e-5) added to the diagonal of
#'   both source and target covariance matrices to stabilize their inverses in
#'   high-dimensional or limited-sample cases.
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
domain_adaptation_coral <- function(source_data, target_data, lambda = 1e-5) {

  regularize_cov <- function(C, eps = 1e-6) {
  # Add a small jitter to the diagonal to ensure positive definiteness
  C + diag(eps * diag(C), nrow(C))}

  cov_source <- cov(source_data) + diag(lambda, ncol(source_data))
  cov_target <- cov(target_data) + diag(lambda, ncol(target_data))
  cov_source <- regularize_cov(cov_source, lambda)
  cov_target <- regularize_cov(cov_target, lambda)

  # Whiten source data. Right-multiplying by M requires cov(Xs %*% M) =
  # t(M) cov_s M = I, i.e. M t(M) = solve(cov_s). R's chol() returns the UPPER
  # factor U with t(U) U = solve(cov_s); the whitener is the LOWER factor
  # t(U) = L (L t(L) = solve(cov_s)), NOT U. Using U left the source unwhitened
  # (aligned covariance off by a large factor).
  chol_decomp_s <- tryCatch(
    t(chol(solve(cov_source))),
    error = function(e) t(chol(MASS::ginv(cov_source)))
  )

  # Recolor the whitened source with the target covariance. chol() (upper) U_t
  # satisfies t(U_t) U_t = cov_target, so cov(Z %*% U_t) = U_t (used as recolor).
  chol_decomp_t <- tryCatch(
    chol(cov_target),
    error = function(e) chol(MASS::ginv(cov_target))
  )

  source_data_aligned <- source_data %*% chol_decomp_s %*% chol_decomp_t

  list(
    weighted_source_data = source_data_aligned,
    target_data = target_data
  )
}
