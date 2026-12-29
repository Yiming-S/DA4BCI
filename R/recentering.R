#' Start Online Recentering
#'
#' @description
#' \code{recenter_init} creates the state for \code{\link{recenter_update}}, which
#' recenters feature vectors or covariance matrices one trial at a time.
#'
#' @param reference Starting reference, for example the mean of the source: a
#'   numeric vector (p) or a covariance matrix (channels × channels). \code{NULL}
#'   starts from the first trial, whose output is then zero or the identity matrix.
#' @param weight Number of trials that the starting reference counts for.
#'   \code{NULL} means 1. It needs a \code{reference}.
#' @param rate Smallest step, from 0 to 1. With 0 the reference is the mean of
#'   all trials so far. A larger value forgets old trials, which follows a drift.
#' @param metric Mean of covariance matrices. \code{"euclid"} is the online form
#'   of \code{\link{euclidean_alignment}}. Feature vectors do not use it.
#'
#' @details
#' With \code{metric = "riemann"} and no starting reference this is the Generic
#' Recentering of Kumar et al. (2024). They step by \eqn{1/(i+1)} at trial
#' \eqn{i}. The step here is \eqn{1/i}, so that the reference is the mean of all
#' trials seen so far.
#'
#' @return List state to be passed to \code{\link{recenter_update}}.
#'
#' @references
#' Kumar et al. (2024). Transfer learning promotes acquisition of individual BCI
#' skills. \emph{PNAS Nexus}, 3(2), pgae076. \doi{10.1093/pnasnexus/pgae076}.
#'
#' @examples
#' state <- recenter_init(reference = c(0, 0), weight = 5, rate = 0.05)
#' @family domain-adaptation
#' @export
recenter_init <- function(reference = NULL, weight = NULL, rate = 0,
                          metric = c("riemann", "euclid")) {
  metric <- match.arg(metric)
  if (!isTRUE(rate >= 0 && rate <= 1)) stop("rate must be between 0 and 1")
  if (is.null(reference)) {
    if (!is.null(weight)) stop("weight needs a starting reference")
    count <- 0
  } else {
    reference <- .check_observation(reference, "reference")
    if (is.matrix(reference)) .spd_power(reference, 1, "reference")
    count <- weight %||% 1
    if (!isTRUE(count > 0 && is.finite(count))) stop("weight must be positive and finite")
  }
  list(reference = reference, count = count, rate = rate, metric = metric)
}


#' Recenter One Trial
#'
#' @description
#' \code{recenter_update} moves the reference toward one trial and then recenters
#' this trial. It uses only the current and earlier trials, and no labels.
#'
#' @param state State list returned by \code{\link{recenter_init}} or by the
#'   previous \code{recenter_update}.
#' @param x One trial: a numeric feature vector (p) or a covariance matrix
#'   (channels × channels).
#'
#' @details
#' A feature vector becomes \code{x - reference}. A covariance matrix \eqn{C}
#' becomes \eqn{W C W}, where \eqn{W} is the inverse square root of the reference.
#' Apply \eqn{W} to the EEG trial itself with \code{transform \%*\% trial}.
#'
#' Recenter the source with its complete mean before you train the classifier.
#' Scale the source and target covariance matrices in the same way. Like other
#' forms of centering, this assumes that the classes are about equally frequent.
#'
#' @return List with \code{state} (updated), \code{output} (the recentered trial)
#'   and \code{transform} (\eqn{W}, or \code{NULL} for a feature vector).
#'
#' @examples
#' set.seed(1)
#' trials <- replicate(20, matrix(rnorm(400), 4, 100), simplify = FALSE)
#' state <- recenter_init()
#' for (trial in trials) {
#'   step <- recenter_update(state, tcrossprod(trial) / ncol(trial))
#'   state <- step$state
#'   aligned_trial <- step$transform %*% trial
#' }
#' @family domain-adaptation
#' @export
recenter_update <- function(state, x) {
  x <- .check_observation(x, "x")
  reference <- state$reference
  count <- state$count + 1
  if (is.null(reference)) {
    reference <- x
  } else if (is.matrix(x) != is.matrix(reference) || length(x) != length(reference)) {
    stop("x must have the same dimensions as the reference")
  } else {
    step <- max(1 / count, state$rate)
    if (is.matrix(x) && state$metric == "riemann") {
      root <- .spd_power(reference, 0.5)
      inverse <- .spd_power(reference, -0.5)
      reference <- root %*% .spd_power(inverse %*% x %*% inverse, step) %*% root
      reference <- (reference + t(reference)) / 2
    } else {
      reference <- reference + step * (x - reference)
    }
  }

  transform <- NULL
  if (is.matrix(x)) {
    transform <- .spd_power(reference, -0.5)
    output <- transform %*% x %*% transform
    output <- (output + t(output)) / 2
  } else {
    output <- x - reference
  }
  state$reference <- reference
  state$count <- count
  list(state = state, output = output, transform = transform)
}


.check_observation <- function(x, name) {
  if (!is.numeric(x)) stop(name, " must be a numeric vector or matrix")
  if (!all(is.finite(x))) stop(name, " must be finite")
  if (!is.matrix(x)) return(x)
  if (nrow(x) != ncol(x)) stop(name, " must be a vector or a square covariance matrix")
  x <- unname(x)
  if (any(abs(x - t(x)) > 1e-8 * (max(abs(x)) + abs(t(x))))) stop(name, " must be symmetric")
  (x + t(x)) / 2
}


# Unlike matrix_power(), this adds no ridge, so it works in any unit.
.spd_power <- function(x, power, name = "x") {
  e <- eigen((x + t(x)) / 2, symmetric = TRUE)
  if (min(e$values) <= 1e-14 * abs(e$values[1L]))
    stop(name, " must be positive definite. Regularize the covariance matrix first.")
  e$vectors %*% (e$values^power * t(e$vectors))
}
