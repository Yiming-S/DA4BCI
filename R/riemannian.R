

#' Riemannian-Distance-Based Alignment (RD)
#'
#' @description
#' Computes the Riemannian distance between regularized source and target
#' covariances, then rotates source features to align their principal axes
#' with the target axes. The rotation preserves the source eigenvalues.
#'
#' @param source_data A numeric matrix representing the source domain, where rows
#'   correspond to observations and columns to features.
#' @param target_data A numeric matrix representing the target domain, with the
#'   same number of columns as \code{source_data}.
#' @param ridge Diagonal regularization added to each sample covariance. With
#'   \code{NULL}, the default, use 1e-6, multiplied by the mean variance of the
#'   domain when this is below 1. A number is used as given.
#' @param pinv_tol Singular values at or below this threshold are omitted when
#'   computing a pseudoinverse if the regular inverse fails.
#'
#' @return A list containing:
#' \describe{
#'   \item{\code{weighted_source_data}}{The source data projected (rotated) to better
#'     match the target domain.}
#'   \item{\code{target_data}}{The original target data (unmodified).}
#'   \item{\code{rotation_matrix}}{A rotation matrix derived via SVD to align
#'     \code{C_source} with \code{C_target}.}
#'   \item{\code{cov_source_aligned}}{The rotated regularized source covariance
#'     \eqn{R^\top C_s R}, where \eqn{R} is \code{rotation_matrix}. This equals
#'     the covariance of \code{weighted_source_data} plus \eqn{\mathrm{ridge}\,I}.}
#'   \item{\code{riemannian_distance}}{Distance between the regularized covariances.}
#' }
#'
#' @details
#' \enumerate{
#'   \item \strong{Riemannian Distance} is computed as \eqn{\sqrt{\sum (\log(\lambda_i))^2}},
#'     where \eqn{\lambda_i} are the eigenvalues of \eqn{C_s^{-1} C_t}.
#'   \item \strong{Procrustes Alignment} uses singular value decomposition (SVD) to find
#'     a rotation matrix that aligns the principal axes of \code{C_source} to
#'     those of \code{C_target}. Each source axis keeps the sign that is
#'     nearer to its target axis.
#' }
#'
#' @references
#' For background on covariance geometry in brain-computer interfaces, see Zanini et al. (2018). \doi{10.1109/TBME.2017.2742541}.
#'
#' @examples
#' set.seed(123)
#' src <- matrix(rnorm(120), 24, 5)
#' tgt <- matrix(rnorm(90, sd = 2), 18, 5)
#' fit <- domain_adaptation_riemannian(src, tgt)
#' fit$riemannian_distance
#' dim(fit$target_data)
#'
#' @export
domain_adaptation_riemannian <- function(source_data,
                                         target_data,
                                         ridge = NULL,
                                         pinv_tol = 1e-10) {


  ## 1. Covariance with ridge regularisation
  regularized_cov <- function(x) {
    C <- cov(x)
    C + diag(if (is.null(ridge)) 1e-6 * .unit_scale(C) else ridge, ncol(x))
  }
  C_source <- regularized_cov(source_data)
  C_target <- regularized_cov(target_data)


  ## 2. Invert C_source
  inv_Cs <- tryCatch(
    solve(C_source),
    error = function(e) {
      sv <- svd(C_source)
      d_inv <- ifelse(sv$d > pinv_tol, 1 / sv$d, 0)
      sv$v %*% diag(d_inv) %*% t(sv$u)  # Moore-Penrose pinv
    }
  )


  ## 3. Riemannian distance
  eig_vals <- eigen(inv_Cs %*% C_target, symmetric = FALSE, only.values = TRUE)$values
  riem_dist <- sqrt(sum(log(Re(eig_vals))^2))  # purely real part is expected


  ## 4. Procrustes-like alignment (rotation)
  U_s <- svd(C_source)$u
  U_t <- svd(C_target)$u
  # Eigenvectors have arbitrary signs. Pair each source axis with the nearer
  # direction of its target axis. Orienting the domains separately can
  # reflect an axis after a small change in the data.
  signs <- ifelse(colSums(U_s * U_t) < 0, -1, 1)
  R <- sweep(U_s, 2, signs, "*") %*% t(U_t)

  C_source_aligned <- t(R) %*% C_source %*% R


  ## 5. Return list
  list(
    weighted_source_data = source_data %*% R,
    target_data          = target_data,
    rotation_matrix      = R,
    cov_source_aligned   = C_source_aligned,
    riemannian_distance  = riem_dist
  )
}



