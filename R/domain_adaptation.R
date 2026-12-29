
#' Unified Interface for Domain Adaptation Methods
#' @name domain_adaptation
#' @aliases domain_adaptation-method
#'
#' @description
#' Provides a single entry point to apply one of several domain adaptation techniques,
#' particularly in EEG-based scenarios. Users can choose among TCA (Transfer Component
#' Analysis), SA (Subspace Alignment), MIDA (Maximum Independence Domain Adaptation),
#' RD (Riemannian Distance), CORAL (Correlation Alignment), GFK (Geodesic Flow Kernel),
#' ART (Aligned Riemannian Transport), PT (Parallel Transport), OT (Optimal Transport),
#' M3D (Manifold-based Multi-step Domain Adaptation), or LSC (Label-Shift Centering).
#' The method-specific parameters are passed via the \code{control} list.
#'
#' @param source_data A numeric matrix or data frame representing the source domain, with
#'   rows as observations and columns as features.
#' @param target_data A numeric matrix or data frame representing the target domain, with
#'   the same number of columns as \code{source_data}.
#' @param method A character string specifying the chosen domain adaptation method. Valid
#'   choices are \code{"tca"}, \code{"sa"}, \code{"mida"}, \code{"rd"}, \code{"coral"},
#'   \code{"gfk"}, \code{"art"}, \code{"pt"}, \code{"ot"}, \code{"m3d"},
#'   or \code{"lsc"}. Defaults to \code{"sa"}.
#' @param control A named list of additional parameters passed to the selected method. For example:
#' \itemize{
#'   \item \code{tca}: \code{k}, \code{sigma}, \code{mu}
#'   \item \code{sa}: \code{k}
#'   \item \code{mida}: \code{k}, \code{sigma}, \code{mu}, \code{max}
#'   \item \code{rd}: (none; covariances computed internally)
#'   \item \code{coral}: \code{lambda}, \code{center}
#'   \item \code{gfk}: \code{dim_subspace}
#'   \item \code{art}: (none; two-argument ART routine)
#'   \item \code{pt}:  (none; two-argument PT routine)
#'   \item \code{ot}: \code{eps}, \code{maxit}, \code{tol}, \code{cost}
#'   \item \code{m3d}: \code{source_labels}, \code{stage1}, \code{stage2},
#'                     \code{l_iter}, \code{lambda_ridge}, \code{eta_kernel},
#'                     \code{label_offset}, \code{expl_var}, \code{max_dim}
#'   \item \code{lsc}: \code{source_labels}, \code{prior_strength}, \code{maxit},
#'                     \code{tol}
#' }
#'
#' @details
#' This function checks the argument \code{method} and dispatches the input data
#' to one of several domain adaptation routines:
#'
#' \describe{
#'   \item{\strong{TCA}}{Transfer Component Analysis: projects source and target
#'   data onto a latent space to reduce distribution mismatch.}
#'   \item{\strong{SA}}{Subspace Alignment: learns a linear alignment between
#'   source and target principal components.}
#'   \item{\strong{MIDA}}{Maximum Independence Domain Adaptation: penalizes
#'   dependence on domain labels. \code{control = list(max = TRUE)} rewards it.}
#'   \item{\strong{RD}}{Riemannian Distance alignment using covariance rotation.}
#'   \item{\strong{CORAL}}{Correlation Alignment: matches second-order statistics
#'   (covariance) via whitening and re-coloring.}
#'   \item{\strong{GFK}}{Geodesic Flow Kernel: interpolates between source and
#'   target subspaces along the Grassmann manifold.}
#'   \item{\strong{ART}}{Aligned Riemannian Transport: aligns covariances by
#'   whitening at the source and coloring with the target SPD geometry.}
#'   \item{\strong{PT}}{Parallel Transport aligns the shrinkage covariance
#'   estimates via the map \eqn{E=(C_T C_S^{-1})^{1/2}}.}
#'   \item{\strong{OT}}{Optimal Transport maps source samples toward the target
#'   using an entropy-regularized transport plan.}
#'   \item{\strong{M3D}}{Manifold-based multi-step Domain adaptation with Dynamic
#'   distribution: two-stage alignment followed by iterative kernel refinement.}
#'   \item{\strong{LSC}}{Label-Shift Centering: removes each domain's mean, corrected
#'   for the estimated class proportions of the target.}
#' }
#'
#' @return A list whose structure depends on the selected \code{method}. Typically, it includes:
#' \describe{
#'   \item{\code{weighted_source_data}}{The adapted source data in the learned or aligned space.}
#'   \item{\code{target_data}}{A transformed version of the target data (if relevant).}
#'   \item{\code{rotation_matrix}}{(RD only) The rotation used to align covariances.}
#'   \item{\code{transformation_matrix}}{(ART/PT) The linear map applied to the source data.}
#'   \item{\code{converged}, \code{residual}}{(OT) Whether the transport plan
#'   met the marginal tolerance and the final maximum absolute marginal error.}
#'   \item{\code{classes}, \code{target_priors}, \code{converged}}{(LSC) The class
#'   labels, their estimated target proportions and whether the fit converged.}
#' }
#'
#' @references
#' Pan et al. (2011). Domain Adaptation via Transfer Component Analysis. \doi{10.1109/TNN.2010.2091281}.
#'
#' Fernando et al. (2013). Unsupervised Visual Domain Adaptation Using Subspace Alignment. \doi{10.1109/ICCV.2013.368}.
#'
#' Sun, Feng and Saenko (2017). Correlation Alignment for Unsupervised Domain Adaptation. \doi{10.1007/978-3-319-58347-1_8}.
#'
#' Gong et al. (2012). Geodesic Flow Kernel for Unsupervised Domain Adaptation. \doi{10.1109/CVPR.2012.6247911}.
#'
#' See the individual method pages for the remaining references.
#'
#' @seealso \code{\link{domain_adaptation_tca}}, \code{\link{domain_adaptation_sa}},
#'   \code{\link{domain_adaptation_mida}}, \code{\link{domain_adaptation_riemannian}},
#'   \code{\link{domain_adaptation_coral}}, \code{\link{domain_adaptation_gfk}},
#'   \code{\link{domain_adaptation_art}}, \code{\link{domain_adaptation_pt}},
#'   \code{\link{domain_adaptation_m3d}}, \code{\link{domain_adaptation_ot}},
#'   \code{\link{domain_adaptation_lsc}}
#'
#' @examples
#' # Simulate data
#' set.seed(123)
#' source_mat <- matrix(rnorm(100), nrow = 20, ncol = 5)
#' target_mat <- matrix(rnorm(100, mean = 2), nrow = 20, ncol = 5)
#'
#' # Example 1: Apply SA (default)
#' res_sa <- domain_adaptation(source_mat, target_mat, method = "sa",
#'                             control = list(k = 3))
#'
#' # Example 2: Apply TCA
#' res_tca <- domain_adaptation(source_mat, target_mat, method = "tca",
#'                              control = list(k = 5, sigma = 1, mu = 0.1))
#'
#' # Check results
#' dim(res_sa$weighted_source_data)
#' dim(res_tca$weighted_source_data)
#'
#' @export


domain_adaptation <- function(source_data,
                              target_data,
                              method  = "sa",
                              control = list()) {

  source_data <- as.matrix(source_data)
  target_data <- as.matrix(target_data)
  if (!is.numeric(source_data) || !is.numeric(target_data) ||
      ncol(source_data) != ncol(target_data))
    stop("Provide numeric matrices with the same number of features.")
  method <- match.arg(method,
                      choices = c("tca", "sa", "mida", "rd",
                                  "coral", "gfk", "art", "pt", "m3d", "ot", "lsc"))

  #TCA
  if (method == "tca") {
    k     <- control$k     %||% 10
    sigma <- control$sigma
    mu    <- control$mu    %||% 1
    return(domain_adaptation_tca(source_data, target_data,
                                 k = k, sigma = sigma, mu = mu))

    # SA
  } else if (method == "sa") {
    k <- control$k %||% 10
    return(domain_adaptation_sa(source_data, target_data, k = k))

    # MIDA
  } else if (method == "mida") {
    k     <- control$k     %||% 10
    sigma <- control$sigma
    mu    <- control$mu    %||% 0.1
    max   <- control$max   %||% FALSE
    return(domain_adaptation_mida(source_data, target_data,
                                  k = k, sigma = sigma, mu = mu, max = max))

    # RD
  } else if (method == "rd") {
    return(domain_adaptation_riemannian(source_data, target_data))

    # CORAL
  } else if (method == "coral") {
    return(domain_adaptation_coral(source_data, target_data,
                                   lambda = control$lambda,
                                   center = control$center %||% TRUE))

    # GFK
  } else if (method == "gfk") {
    dim_sub <- control$dim_subspace %||% 10
    return(domain_adaptation_gfk(source_data, target_data, dim_sub))

    # ART
  } else if (method == "art") {                  # two-argument ART routine
    return(domain_adaptation_art(source_data, target_data))

    # PT
  } else if (method == "pt") {
    return(domain_adaptation_pt(source_data, target_data))

    # OT
  } else if (method == "ot") {      # Entropy-Regularized OT (Sinkhorn–Knopp) with Barycentric Mapping
    eps     <- control$eps
    maxit   <- control$maxit  %||% 1000
    tol     <- control$tol    %||% 1e-7
    cost    <- control$cost   %||% "sqeuclidean"
    return(domain_adaptation_ot(source_data, target_data, eps = eps, maxit = maxit,
                                tol = tol, cost = cost))
    # M3D
  } else if (method == "m3d") {

    if (is.null(control$source_labels))
      stop("method = 'm3d' requires  control$source_labels")

    return(domain_adaptation_m3d(
      source_data   = source_data,
      source_labels = control$source_labels,
      target_data   = target_data,
      stage1        = control$stage1,
      stage2        = control$stage2,
      l_iter        = control$l_iter        %||% 10,
      lambda_ridge  = control$lambda_ridge  %||% 1e-2,
      eta_kernel    = control$eta_kernel    %||% 0.1,
      label_offset  = control$label_offset  %||% 0,
      expl_var      = control$expl_var      %||% 0.90,
      max_dim       = control$max_dim       %||% 30))

    # LSC
  } else if (method == "lsc") {
    if (is.null(control$source_labels))
      stop("method = 'lsc' requires control$source_labels")
    return(domain_adaptation_lsc(
      source_data    = source_data,
      source_labels  = control$source_labels,
      target_data    = target_data,
      prior_strength = control$prior_strength %||% 10,
      maxit          = control$maxit          %||% 500,
      tol            = control$tol            %||% 1e-6))
  }
}


#' @importFrom stats cov dist median prcomp sd
NULL

# Columns created by plot_data_comparison() and evaluated by ggplot2::aes().
utils::globalVariables(c("PC1", "PC2", "Label"))
