
#' Manifold-based Multi-step Domain Adaptation (M3D)
#'
#' @description
#' The `domain_adaptation_m3d` function performs two-stage manifold-based domain
#' adaptation using a dynamic distribution alignment strategy. It first reduces
#' domain discrepancy via kernel-based or subspace-based alignment (e.g., TCA, SA),
#' followed by iterative refinement of class-aware alignment with pseudo-labels.
#'
#' @param source_data A numeric matrix representing the source domain (rows = samples,
#'   columns = features).
#' @param source_labels A factor or vector with one nonmissing label per source row.
#' @param target_data A numeric matrix representing the target domain with the same
#'   number of columns as \code{source_data}.
#' @param stage1 A list specifying the method and control parameters for the first
#'   alignment stage. Passing \code{NULL} uses the default TCA configuration
#'   with automatic dimension and bandwidth selection. When the second stage is
#'   SA, the automatic dimension stays below the number of trials in each domain.
#' @param stage2 A list specifying the method and control parameters for the second
#'   alignment stage. Passing \code{NULL} uses SA. When \code{control} has no
#'   \code{k}, the second stage uses the \code{k} of the first.
#' @param l_iter Number of iterations for label refinement and class-wise alignment. Default: 10.
#' @param lambda_ridge Regularization strength for the ridge regression step. Default: 1e-2.
#' @param eta_kernel Weight for class-aware kernel alignment term. Default: 0.1.
#' @param label_offset Optional offset to shift the pseudo-labels. Default: 0.
#' @param expl_var Explained variance threshold (used in PCA-based dimension selection). Default: 0.90.
#' @param max_dim Maximum cap for automatically selected subspace dimension. Default: 30.
#'
#' @details
#' \strong{Multi-step Manifold Alignment with Dynamic Distribution (M3D)} proceeds as:
#' \enumerate{
#'   \item Use stage-1 transformation (e.g., TCA) to reduce marginal domain shift.
#'   \item Apply a stage-2 transformation (e.g., SA) to further align subspaces.
#'   \item Construct a kernel matrix over aligned features and apply a class-aware MMD
#'         penalty using pseudo-labels for the target domain.
#'   \item Iteratively update pseudo-labels via ridge regression and recompute
#'         dynamic alignment matrices.
#'   \item Perform eigen-decomposition on the final kernel matrix to extract features
#'         in the aligned manifold space.
#' }
#'
#' This implementation is based on the M3D framework proposed in:
#' Luo, T. et al. (2024). M3D: Manifold-based domain adaptation with dynamic distribution for
#' non-deep transfer learning in cross-subject and cross-session EEG-based emotion recognition.
#' \emph{arXiv preprint arXiv:2404.15615}.
#'
#' @return A list with:
#' \describe{
#'   \item{\code{weighted_source_data}}{The aligned source features after two-stage transformation and M3D refinement.}
#'   \item{\code{target_data}}{The aligned target features in the same latent manifold space.}
#' }
#'
#' @examples
#' set.seed(1)
#' src <- matrix(rnorm(100 * 20), nrow = 100)
#' tgt <- matrix(rnorm(100 * 20, mean = 1), nrow = 100)
#' labels <- sample(1:3, 100, replace = TRUE)
#' out <- domain_adaptation_m3d(src, labels, tgt)
#' str(out$weighted_source_data)
#' str(out$target_data)
#'
#' @references
#' Luo, T., Zhang, J., Qiu, Y., Zhang, L., Hu, Y., Yu, Z., & Liang, Z. (2024).
#' M3D: Manifold-based domain adaptation with dynamic distribution for non-deep transfer learning
#' in cross-subject and cross-session EEG-based emotion recognition.
#' \emph{arXiv preprint} arXiv:2404.15615.
#'
#' @export
#'
domain_adaptation_m3d <- function(
    source_data, source_labels, target_data,
    stage1 = list(method = "tca", control = list()),
    stage2 = list(method = "sa", control = list()),
    l_iter = 10, lambda_ridge = 1e-2, eta_kernel = 0.1, label_offset = 0,
    expl_var = 0.90, max_dim = 30)
{

  if (length(source_labels) != nrow(source_data) || anyNA(source_labels)) {
    stop("source_labels must have one nonmissing label per source row")
  }
  to_onehot <- function(y) {
    y <- factor(y); Y <- outer(as.integer(y), seq_along(levels(y)), "==") * 1
    colnames(Y) <- levels(y); list(Y = Y, levels = levels(y))
  }
  center_kernel <- function(K) {
    n <- nrow(K); H <- diag(n) - 1/n; H %*% K %*% H
  }
  auto_dim <- function(X, keep = expl_var, cap = max_dim) {
    # Using prcomp for better stability
    pca <- prcomp(X, scale. = TRUE, center = TRUE)
    cum_var <- cumsum(pca$sdev^2) / sum(pca$sdev^2)
    pmin(which(cum_var >= keep)[1], cap, na.rm = TRUE)
  }

  # Explicit NULL selects the same configurations as omitted arguments.
  stage1 <- stage1 %||% list(method = "tca", control = list())
  stage2 <- stage2 %||% list(method = "sa", control = list())

  # Auto-dimensioning
  if (is.null(stage1$control$k)) {
    cap <- max_dim
    # SA keeps fewer components than a domain has trials. It would drop the
    # rest whatever they carry, because TCA equalizes their variance.
    if (identical(stage2$method, "sa"))
      cap <- max(1, min(cap, nrow(source_data) - 1, nrow(target_data) - 1))
    stage1$control$k <- auto_dim(rbind(source_data, target_data), cap = cap)
  }
  # TCA components have equal variance, so SA would drop arbitrary ones.
  if (is.null(stage2$control$k))
    stage2$control$k <- stage1$control$k
  if (is.null(stage2$control$dim_subspace))
    stage2$control$dim_subspace <- min(stage1$control$k, max_dim)

  # Stage-1 / Stage-2: Initial Transformation
  da1 <- domain_adaptation(source_data, target_data,
                           method = stage1$method, control = stage1$control)
  Zs1 <- da1$weighted_source_data;  Zt1 <- da1$target_data

  da2 <- domain_adaptation(Zs1, Zt1,
                           method = stage2$method, control = stage2$control)
  Zs <- da2$weighted_source_data; Zt <- da2$target_data
  K_all <- if (!is.null(da2$K)) da2$K else tcrossprod(rbind(Zs, Zt))
  K_all <- center_kernel(K_all)

  n_s <- nrow(Zs); n_t <- nrow(Zt); n_all <- n_s + n_t
  idx_s <- 1:n_s; idx_t <- (n_s + 1):n_all
  oh <- to_onehot(source_labels); Ysrc <- oh$Y
  Kss <- K_all[idx_s, idx_s, drop = FALSE]; Kts <- K_all[idx_t, idx_s, drop = FALSE]

  # Initial pseudo-labels
  W <- solve(Kss + lambda_ridge * diag(n_s), Ysrc)
  Y_t <- apply(Kts %*% W, 1, which.max)

  # Iterative alignment to find the best M matrix
  Z_all <- rbind(Zs, Zt)
  M <- matrix(0, n_all, n_all) # Initialize M
  for (it in seq_len(l_iter)) {
    M0 <- matrix(-1/(n_s*n_t), n_all, n_all)
    M0[idx_s, idx_s] <- 1/n_s^2; M0[idx_t, idx_t] <- 1/n_t^2

    Mc <- matrix(0, n_all, n_all)
    for (c in seq_len(ncol(Ysrc))) {
      in_s <- idx_s[ Ysrc[,c] == 1 ]
      in_t <- idx_t[ Y_t      == c ]
      if (!length(in_s) || !length(in_t)) next
      Mc[in_s,in_s] <- Mc[in_s,in_s] + 1/length(in_s)^2
      Mc[in_t,in_t] <- Mc[in_t,in_t] + 1/length(in_t)^2
      Mc[in_s,in_t] <- Mc[in_s,in_t] - 1/(length(in_s)*length(in_t))
      Mc[in_t,in_s] <- Mc[in_t,in_s] - 1/(length(in_s)*length(in_t))
    }

    tr_Mc <- sum(Z_all * (Mc %*% Z_all))
    tr_tot <- tr_Mc + sum(Z_all * (M0 %*% Z_all))
    mu <- if (tr_tot < 1e-12) 0 else tr_Mc / tr_tot
    M <- (1 - mu) * M0 + mu * Mc

    Hs <- Kss + eta_kernel * M[idx_s, idx_s]
    W <- solve(Hs + lambda_ridge * diag(n_s), Ysrc - label_offset)
    Y_t <- apply(Kts %*% W, 1, which.max)
  }


  # 1. Construct the final, fully aligned kernel matrix
  K_aligned <- K_all + eta_kernel * M

  # 2. Perform eigendecomposition (like Kernel PCA)
  # This finds the principal components in the aligned kernel space.
  eig_decomp <- eigen(K_aligned, symmetric = TRUE)

  # 3. Create the transformed features
  # The new features are the projections onto the eigenvectors,
  # scaled by the sqrt of eigenvalues.
  # We only keep components with positive eigenvalues.
  k <- min(stage2$control$dim_subspace, n_all)

  eigenvalues <- eig_decomp$values[1:k]
  eigenvectors <- .orient_columns(eig_decomp$vectors[, seq_len(k), drop = FALSE])

  # Preserve the requested shape without magnifying null-space roundoff.
  cutoff <- n_all * .Machine$double.eps * max(0, eigenvalues[1])
  eigenvalues[eigenvalues <= cutoff] <- 0

  # The new feature representation for ALL data
  Z_all_transformed <- sweep(eigenvectors, 2L, sqrt(eigenvalues), "*")

  # 4. Split back into source and target
  Zs_transformed <- Z_all_transformed[idx_s, , drop = FALSE]
  Zt_transformed <- Z_all_transformed[idx_t, , drop = FALSE]

  # Return the NEW, TRANSFORMED features
  list(
    weighted_source_data = Zs_transformed,
    target_data = Zt_transformed
  )
}
