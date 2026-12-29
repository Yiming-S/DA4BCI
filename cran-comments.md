## DA4BCI 0.3.0

This is a new package. It replaces version 0.2.0, which was submitted on
2026-12-18 and was still in the queue for new packages. Version 0.3.0 corrects
the CORAL and RD methods and the defaults of TCA, MIDA and M3D. NEWS.md lists
the changes.

The package aligns EEG feature matrices across sessions or participants and
measures distribution shift. All examples use simulated data and run offline.
The source package excludes raw EEG recordings and repository tutorials.

## Local check on 2026-12-29

I ran R CMD check --as-cran on macOS (Apple Silicon) with R 4.4.2. It reported
0 errors, 0 warnings and 3 notes.

- The package is a new submission.
- This installation could not verify the current time.
- The HTML version of the manual could not be checked. The HTML Tidy that comes
  with macOS dates from 2006 and does not know the main element of HTML5, and
  the V8 package is not installed.

The check ran the examples for all 32 exported functions, passed all 658
testthat expectations with no skips, and built the PDF manual. All URLs in the
package are valid. citation("DA4BCI") returns the Zenodo DOI that covers all
versions.
