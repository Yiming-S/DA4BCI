
#####################################
#' Maximum/Minimum Independence Domain Adaptation (MIDA)
#'
#' @description
#' The `domain_adaptation_mida` function augments source and target data with
#' domain labels (0 for source, 1 for target) and applies a kernel-based approach
#' (via HSIC) to either \emph{maximize} or \emph{minimize} the dependence between
#' the feature space and these domain labels. By setting \code{max = TRUE} or
#' \code{max = FALSE}, one can highlight or suppress domain-specific differences.
#'
#' @param source_data A numeric matrix representing the source domain,
#'   with rows as observations and columns as features.
#' @param target_data A numeric matrix representing the target domain,
#'   with the same number of columns as \code{source_data}.
#' @param k An integer specifying the number of projected components
#'   to retain in the final subspace. Default is 10.
#' @param sigma A numeric bandwidth parameter for the RBF kernel used
#'   in the domain-adaptation procedure. With \code{NULL}, the default, use
#'   \code{sigma_med(source_data, target_data)}. The kernel also sees a 0/1
#'   domain column, so rescale features that are much smaller than 1.
#' @param mu Positive weight on projected variance (default = 0.1).
#' @param max A logical indicating whether to maximize (\code{TRUE}) or minimize
#'   (\code{FALSE}) the domain dependence. Default is \code{TRUE}.
#'
#' @return A list containing:
#' \describe{
#'   \item{\code{weighted_source_data}}{Source data transformed into the MIDA subspace.}
#'   \item{\code{target_data}}{Target data transformed into the same MIDA subspace.}
#'   \item{\code{eigenvalue}}{The matrix of top \code{k} eigenvectors used for the projection.}
#' }
#'
#' @details
#' The augmented features use an RBF kernel K. The domain kernel D is 1 for
#' observations from the same domain and 0 otherwise. With centering matrix H,
#' \code{max = FALSE} uses the leading eigenvectors of
#' \eqn{K(\mu H - HDH)K}, the independence objective in Eq. (7) of Yan et al.
#' The default \code{max = TRUE} retains the package's dependence-seeking
#' mode and uses the opposite sign for the domain term.
#'
#' @references
#' Yan et al. Learning Domain-Invariant Subspace Using Domain Features and
#' Independence Maximization. \doi{10.1109/TCYB.2016.2633306}.
#'
#' @examples
#' set.seed(123)
#' src <- matrix(rnorm(100), nrow = 20, ncol = 5)
#' tgt <- matrix(rnorm(100, mean = 3), nrow = 20, ncol = 5)
#'
#' # Maximize domain dependence
#' res_mida_max <- domain_adaptation_mida(src, tgt, k = 3, mu = 0.1, max = TRUE)
#' aligned_src_max <- res_mida_max$weighted_source_data
#'
#' # Minimize domain dependence
#' res_mida_min <- domain_adaptation_mida(src, tgt, k = 3, mu = 0.1, max = FALSE)
#' aligned_src_min <- res_mida_min$weighted_source_data
#'
#' @export
#####################################

domain_adaptation_mida <- function(source_data, target_data,
                                   k = 10, sigma = NULL, mu = 0.1,
                                   max = TRUE) {
  n_s <- nrow(source_data)
  n_t <- nrow(target_data)

  if (!is.finite(mu) || mu <= 0) stop("mu must be positive")
  domain <- c(rep(0, n_s), rep(1, n_t))
  augmented <- cbind(rbind(source_data, target_data), domain)
  K <- rbf_kernel(augmented, augmented,
                  .bandwidth(source_data, target_data, sigma))
  diag(K) <- 1
  # HKdH is twice the outer product of the centered binary indicator.
  KH <- K - rowMeans(K)
  direction <- KH %*% domain
  sign_d <- if (max) 2 else -2
  objective <- mu * tcrossprod(KH) + sign_d * tcrossprod(direction)
  W <- .orient_columns(.leading_vectors(objective, k))
  Z <- K %*% W
  list(weighted_source_data = Z[seq_len(n_s), , drop = FALSE],
       target_data = Z[-seq_len(n_s), , drop = FALSE], eigenvalue = W)
}
