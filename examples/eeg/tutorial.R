# Compare a source-only ridge LDA decoder across runs and participants.
library(DA4BCI)
args <- commandArgs(trailingOnly = TRUE)
arg <- function(key) {
  i <- match(key, args)
  if (is.na(i)) return(NULL)
  if (i == length(args)) stop("Missing value for ", key)
  args[[i + 1L]]
}
root <- arg("--edf-dir")
out <- arg("--output")
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
here <- dirname(normalizePath(script))
runs <- c("S001R04", "S001R08", "S002R04")
channels <- c("FC3", "FC4", "C3", "CZ", "C4", "CP3", "CP4")
features <- c(paste0(channels, "_8_12"), paste0(channels, "_13_30"))

extract <- function(name) {
  path <- file.path(root, substr(name, 1, 4), paste0(name, ".edf"))
  h <- edfReader::readEdfHeader(path)
  info <- as.data.frame(h$sHeaders)
  ids <- match(channels, toupper(sub("[.]+$", "", info$label)))
  stopifnot(!anyNA(ids), all(info$physicalDim[ids] == "uV"), all(info$sRate[ids] == 160))
  signals <- edfReader::readEdfSignals(h, signals = c(ids, which(info$isAnnotation)))
  raw <- vapply(ids, function(i) signals[[info$label[i]]]$signal, numeric(info$sLength[ids[1]]))
  events <- signals[["EDF Annotations"]]$annotations
  events <- events[events$annotation %in% c("T1", "T2"), ]
  n <- 3L * 160L
  f <- (0:(n - 1)) * 160 / n
  hann <- 0.5 - 0.5 * cos(2 * pi * (0:(n - 1)) / (n - 1))
  start <- round(events$onset * 160)
  stopifnot(all(events$duration >= 3), all(start + n <= nrow(raw)))
  values <- t(vapply(start, function(s) {
    x <- raw[s + seq_len(n), , drop = FALSE]
    x <- sweep(x, 2, colMeans(x), "-") * hann
    power <- Mod(mvfft(x) / n)^2
    log(c(colSums(power[f >= 8 & f <= 12, ]), colSums(power[f >= 13 & f <= 30, ])))
  }, numeric(length(features))))
  colnames(values) <- features
  data.frame(run = name, sample = start, label = as.integer(sub("T", "", events$annotation)), values)
}

# Equal priors and source-only class means and pooled covariance.
lda_score <- function(x, labels, target) {
  means <- rbind(colMeans(x[labels == 1, , drop = FALSE]),
                 colMeans(x[labels == 2, , drop = FALSE]))
  residual <- x - means[labels, , drop = FALSE]
  pooled <- crossprod(residual) / (nrow(x) - 2)
  regularized <- pooled + diag(ncol(x)) * (0.01 * mean(diag(pooled)))
  weight <- solve(regularized, means[2, ] - means[1, ])
  drop(sweep(target, 2, colMeans(means), "-") %*% weight)
}

data <- if (is.null(root)) {
  read.csv(file.path(here, "features.csv"), stringsAsFactors = FALSE)
} else {
  do.call(rbind, lapply(runs, extract))
}
stopifnot(identical(names(data), c("run", "sample", "label", features)),
          all(table(factor(data$run, levels = runs)) == 15),
          all(is.finite(as.matrix(data[, features]))))
if (!is.null(out)) {
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  write.csv(data, file.path(out, "features.csv"), row.names = FALSE)
}
source_run <- data[data$run == runs[1], ]
x <- as.matrix(source_run[, features])
rows <- predictions <- list()
for (name in runs[-1]) {
  target_run <- data[data$run == name, ]
  y <- as.matrix(target_run[, features])
  bw <- sigma_med(x, y)
  for (method in c("baseline", "coral", "sa", "pt")) {
    if (method == "baseline") {
      a <- x
      b <- y
    } else {
      control <- if (method == "sa") list(k = 3) else list()
      fit <- domain_adaptation(x, y, method, control)
      a <- fit$weighted_source_data
      b <- fit$target_data
    }
    score <- lda_score(a, source_run$label, b)
    prediction <- 1L + as.integer(score > 0)
    # Only scoring uses the target class labels.
    truth <- target_run$label
    correct <- sum(prediction == truth)
    m <- distanceSummary(a, b, sigma = bw, include = c("MMD", "Energy"))
    rows[[length(rows) + 1L]] <- data.frame(
      target = name, method, dimensions = ncol(a), correct, total = nrow(b),
      accuracy = correct / nrow(b), mmd = m$MMD, energy = m$Energy)
    predictions[[length(predictions) + 1L]] <- data.frame(
      target = name, method, sample = target_run$sample, truth, prediction, score)
    cat(sprintf("%s  %-8s  %2d/%d  MMD %.6f  Energy %.6f\n",
                name, method, correct, nrow(b), m$MMD, m$Energy))
    if (!is.null(out)) {
      write.table(rbind(a, b), file.path(out, paste0(name, "-", method, ".csv")),
                  sep = ",", col.names = FALSE, row.names = FALSE)
    }
  }
}
if (!is.null(out)) {
  write.csv(do.call(rbind, rows), file.path(out, "summary.csv"), row.names = FALSE)
  write.csv(do.call(rbind, predictions), file.path(out, "predictions.csv"), row.names = FALSE)
}
