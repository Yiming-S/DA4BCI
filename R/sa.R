
#####################################
#' Subspace Alignment (SA)
#'
#' @description
#' The `domain_adaptation_sa` function aligns principal component subspaces
#' between the source and target data. By performing separate PCA on each domain,
#' it obtains principal components for both, then learns a linear transformation
#' matrix that maps the source subspace to the target subspace, effectively reducing
#' distribution mismatch in a lower-dimensional feature space.
#'
#' @param source_data A numeric matrix representing the source domain (rows = observations,
#'   columns = features).
#' @param target_data A numeric matrix representing the target domain, with the same
#'   number of columns as \code{source_data}.
#' @param k An integer specifying the number of principal components to retain
#'   (default = 10). The feature count and each centered sample size (n - 1)
#'   bound the number of components.
#'
#' @details
#' \strong{Subspace Alignment} proceeds as follows:
#' \enumerate{
#'   \item Perform PCA on \code{source_data} and \code{target_data} separately,
#'   each extracting the top \code{k} principal components, denoted \eqn{Z_s} and
#'   \eqn{Z_t}.
#'   \item Compute the alignment matrix \eqn{W = Z_s^T Z_t}, which linearly maps
#'   the source subspace onto the target subspace.
#'   \item Project the original source data (in PCA space) using \eqn{W} to
#'   obtain an aligned representation.
#'   \item The target data is already in its own PCA space, so it's returned
#'   for consistent comparison.
#' }
#'
#' @return A list containing:
#' \describe{
#'   \item{\code{weighted_source_data}}{The aligned source data, projected
#'     into the target's subspace.}
#'   \item{\code{target_data}}{The PCA-projected target data for consistent
#'     representation.}
#'   \item{\code{eigenvalue}}{The transformation matrix \eqn{W} used to align
#'     the source principal components with the target's.}
#' }
#'
#' @references
#' Fernando et al. (2013). Unsupervised Visual Domain Adaptation Using Subspace Alignment. \doi{10.1109/ICCV.2013.368}.
#'
#' @examples
#' set.seed(123)
#' src <- matrix(rnorm(100), nrow = 20, ncol = 5)
#' tgt <- matrix(rnorm(100, mean = 2), nrow = 20, ncol = 5)
#'
#' # Retain 3 principal components
#' sa_result <- domain_adaptation_sa(src, tgt, k = 3)
#' aligned_source <- sa_result$weighted_source_data
#' aligned_target <- sa_result$target_data
#'
#' dim(aligned_source)  # 20 x 3
#' dim(aligned_target)  # 20 x 3
#'
#' @export
#####################################

domain_adaptation_sa <- function(source_data, target_data, k = 10) {
  if (ncol(source_data) != ncol(target_data)) {
    stop("Source and target must have the same feature count")
  }
  k <- min(k, ncol(source_data), nrow(source_data) - 1L, nrow(target_data) - 1L)
  if (!is.finite(k) || k < 1 || k != floor(k)) {
    stop("SA requires positive integer k and at least two rows per domain")
  }

  pca <- function(X) {
    centered <- scale(X, center = TRUE, scale = FALSE)
    sd <- sqrt(colSums(centered^2) / (nrow(X) - 1L))
    sd[sd == 0] <- 1
    scaled <- sweep(centered, 2L, sd, "/")
    basis <- .orient_columns(svd(scaled, nu = 0, nv = k)$v)
    list(basis = basis, scores = scaled %*% basis)
  }

  src <- pca(source_data)
  tgt <- pca(target_data)
  W <- crossprod(src$basis, tgt$basis)
  list(weighted_source_data = src$scores %*% W,
       target_data = tgt$scores, eigenvalue = W)
}
