#' Transfer Component Analysis (TCA) for Domain Adaptation
#'
#' @description
#' This function implements TCA to align source and target data distributions,
#' reducing cross-domain mismatch.
#'
#' @param source_data A numeric matrix (observations by rows, features by columns)
#'   representing the source domain.
#' @param target_data A target matrix with the same feature columns as the source.
#' @param k An integer specifying the number of latent components. Default = 10.
#' @param sigma A numeric value for the RBF kernel bandwidth. With \code{NULL},
#'   the default, use \code{sigma_med(source_data, target_data)}.
#' @param mu A positive regularization term. Default = 1.
#'
#' @return A list containing:
#' \describe{
#'   \item{weighted_source_data}{Transformed source data in TCA subspace.}
#'   \item{target_data}{Transformed target data in TCA subspace.}
#'   \item{eigenvalue}{Projection coefficients normalized in the centered kernel metric.}
#' }
#'
#' @references
#' Pan et al. (2011). Domain Adaptation via Transfer Component Analysis. \doi{10.1109/TNN.2010.2091281}.
#'
#' @examples
#' set.seed(123)
#' src <- matrix(rnorm(100), nrow=20, ncol=5)
#' tgt <- matrix(rnorm(100, mean=2), nrow=20, ncol=5)
#' res <- domain_adaptation_tca(src, tgt, k = 5, mu = 0.1)
#' str(res)
#'
#' @export

domain_adaptation_tca <- function(source_data, target_data,
                                  k = 10,
                                  sigma = NULL,
                                  mu = 1) {

  if (!is.finite(mu) || mu <= 0) stop("mu must be positive")
  ns <- nrow(source_data)
  X <- rbind(source_data, target_data)
  K <- rbf_kernel(X, X, .bandwidth(source_data, target_data, sigma))
  diag(K) <- 1
  a <- rowMeans(K[, seq_len(ns), drop = FALSE]) -
       rowMeans(K[, -seq_len(ns), drop = FALSE])

  # For A = mu I + a a', apply sqrt(mu) A^(-1/2) as a rank-one update.
  # Solving the symmetric problem for A^(-1/2) K H K A^(-1/2)
  # preserves the generalized eigenvectors after back-transformation.
  size <- sum(a^2)
  whiten <- function(V) {
    if (size == 0) return(V)
    V - ((1 - sqrt(mu / (mu + size))) / size) * (a %*% crossprod(a, V))
  }
  C <- whiten(K - rowMeans(K))
  W <- whiten(.leading_vectors(tcrossprod(C), k))
  Z <- K %*% W
  norms <- sqrt(colSums(scale(Z, center = TRUE, scale = FALSE)^2))
  valid <- norms > max(norms) * sqrt(.Machine$double.eps * nrow(X))
  if (!any(valid)) stop("TCA requires a nonconstant kernel")
  W <- sweep(W[, valid, drop = FALSE], 2L, norms[valid], "/")
  W <- .orient_columns(W)
  Z <- K %*% W
  list(weighted_source_data = Z[seq_len(ns), , drop = FALSE],
       target_data = Z[-seq_len(ns), , drop = FALSE], eigenvalue = W)
}

# Select the largest algebraic eigenvalues, including for indefinite MIDA.
.leading_vectors <- function(M, k) {
  if (!is.finite(k) || k < 1 || k != floor(k)) stop("k must be a positive integer")
  n <- nrow(M)
  k <- min(k, n)
  if (n > 512 && k < n / 2) {
    eig <- RSpectra::eigs_sym(M, k, which = "LA",
                              opts = list(initvec = sin(seq_len(n)), tol = 1e-12))
    if (ncol(eig$vectors) == k) {
      return(eig$vectors[, order(eig$values, decreasing = TRUE), drop = FALSE])
    }
  }
  eigen(M, symmetric = TRUE)$vectors[, seq_len(k), drop = FALSE]
}

# Fix the sign ambiguity of each real vector using its largest loading.
.orient_columns <- function(V) {
  pivots <- cbind(apply(abs(V), 2L, which.max), seq_len(ncol(V)))
  sweep(V, 2L, ifelse(V[pivots] < 0, -1, 1), "*")
}
