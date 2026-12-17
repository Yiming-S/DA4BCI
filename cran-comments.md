## DA4BCI 0.2.0

This is the first CRAN submission of DA4BCI. The package aligns EEG
feature matrices across sessions or participants and measures distribution
shift. All examples use simulated data and run offline. The source package
excludes raw EEG recordings and repository tutorials.

## Local checks on 2026-12-17

I ran R CMD check --as-cran on the same source archive on macOS
(Apple Silicon) with two versions of R.

- R-devel (2026-12-16 r91107) reported 0 errors, 0 warnings and 1 note
  identifying the package as a new submission.
- R 4.4.2 reported 0 errors, 0 warnings and 2 notes. In addition to the
  new submission note, this installation could not verify the current
  time. The timestamp check passed on R-devel.

Both checks ran examples for all 29 exported functions, passed all 397
testthat expectations with no skips, and checked the PDF and HTML manuals.
I verified that citation("DA4BCI") returns the Zenodo DOI for version 0.2.0.

## Cross-platform checks

GitHub Actions passed on Ubuntu, macOS and Windows with R 4.6.2 on
2026-12-17 (commit e64cea5, run 50147316200). These checks preceded the
addition of inst/CITATION and the maintainer email update. The R code
and tests are unchanged.

## Win-builder on 2026-12-17

Win-builder checked the same source archive on Windows Server 2022 x64
with R 4.6.2 (R-release). It reported 0 errors, 0 warnings and 1 note.
All 397 testthat expectations passed with no skips. Examples and both
manual formats passed.

The incoming feasibility note identifies this as a new submission and
flags "et" and "al" in DESCRIPTION. These words form the abbreviation
"et al." in the references to Pan et al. (2011) and Fernando et al. (2013).

Win-builder also checked the earlier archive on Windows R-devel
(2026-12-16 r91107). It reported 0 errors, 0 warnings and the same
incoming feasibility note. All 397 expectations passed with no skips.
That archive used the previous maintainer email. The subsequent README
update repeats the version citation at the top of the page. Neither
change affects the R code or tests.
