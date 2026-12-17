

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
#' @param ridge Diagonal regularization added to each sample covariance.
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
#'     those of \code{C_target}.
#' }
#'
#' @examples
#' set.seed(123)
#' # Define parameters for generating source and target data
#' n_s <- n_t <- 10  # number of samples
#' fs <- 160         # sampling frequency
#' t_seconds <- 3    # duration in seconds
#'
#' # Calculate adjusted sample sizes (rows of the data matrix)
#' adj_n_s <- n_s * fs * t_seconds
#' adj_n_t <- n_t * fs * t_seconds
#'
#' # Generate source (src) and target (tgt) data
#' src <- matrix(rnorm(adj_n_s * 50), adj_n_s, 50)
#' tgt <- matrix(rnorm(adj_n_t * 50, sd = 3), adj_n_t, 50)
#'
#' # Perform domain adaptation
#' da <- domain_adaptation_riemannian(src, tgt)
#' Z_s <- da$weighted_source_data  # aligned source data
#' Z_t <- da$target_data           # original target data
#'
#' # Load visualization libraries
#' library(ggplot2)
#' library(gridExtra)
#'
#' # Compare distributions before and after alignment
#' plots <- plot_data_comparison(src, tgt, Z_s, Z_t,
#'                               description = "Normal")
#' combined_plot <- grid.arrange(plots$p1, plots$p2, ncol = 2,
#'                               top = paste("Method: riemannian",
#'                               "Normal Dist (Another Variant)"))
#' print(combined_plot)
#'
#' @export
domain_adaptation_riemannian <- function(source_data,
                                         target_data,
                                         ridge = 1e-6,
                                         pinv_tol = 1e-10) {


  ## 1. Covariance with ridge regularisation
  C_source <- cov(source_data) + diag(ridge, ncol(source_data))
  C_target <- cov(target_data) + diag(ridge, ncol(target_data))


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
  # Orient each axis by its largest loading so LAPACK sign choices cancel.
  orient <- function(u) {
    idx <- cbind(apply(abs(u), 2, which.max), seq_len(ncol(u)))
    sweep(u, 2, sign(u[idx]), "*")
  }
  R <- orient(U_s) %*% t(orient(U_t))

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



