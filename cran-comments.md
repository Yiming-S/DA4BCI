## DA4BCI 0.2.0

This is the first CRAN submission of DA4BCI. The package aligns EEG feature
matrices across recordings and provides distribution shift diagnostics.
All examples use simulated data and run without external downloads.
The source package excludes raw EEG recordings and the repository tutorials.

## Local checks

Both checks used the same source archive on macOS (Apple Silicon).

- R-devel (2026-12-16 r91107), R CMD check --as-cran, 0 errors, 0 warnings,
  1 note for a new submission.
- R 4.4.2, R CMD check --as-cran, 0 errors, 0 warnings, 2 notes. One is the
  new submission note. The older R installation could not verify the
  current time. The R-devel timestamp check passed on the same archive.

Both runs executed the examples for all 29 exported functions and passed
all 397 testthat expectations. The PDF and HTML manuals passed both checks.
