# Classify a second EEG recording in R

Install [the package](../../README.md#installation) and run this command from the repository root. The [feature table](features.csv) is included in this checkout, so the example works offline. Each row holds a run identifier, zero-based starting sample, class label and 14 numeric features. Only the 14 features enter the adaptation methods.

```sh
Rscript --vanilla examples/eeg/tutorial.R --output eeg-results
```

## Expected results

Train on S001R04. Adapt separately to each target run. Counts show correct predictions out of 15 trials per target.

| Target | No adaptation | CORAL | SA, k = 3 | PT |
| --- | ---: | ---: | ---: | ---: |
| S001R08, same participant | 7/15 | 7/15 | 9/15 | 9/15 |
| S002R04, different participant | 7/15 | 8/15 | 2/15 | 8/15 |

The example uses the entire unlabeled target run during adaptation. For each method, train a separate linear discriminant classifier on the returned source matrix and the source labels. Predict on the paired target matrix. Target labels enter only when scoring predictions. This offline design assumes all target trials are available together.

The classifier uses equal priors. It adds 0.01 times the average diagonal of the pooled within-class covariance to each diagonal entry. A positive score predicts T2 (2), otherwise T1 (1). CORAL and PT use their defaults. SA reduces 14 columns to three.

Inspect `summary.csv` for accuracy, maximum mean discrepancy (MMD) and energy distance. The MMD bandwidth is the median heuristic on the original pair and stays fixed within each target comparison. On S002R04, SA reduces both distances but gets only 2 trials correct. Changes in dimension and scale affect distances. These two runs illustrate the workflow and cannot establish a ranking of the methods.

`predictions.csv` contains one score and prediction per trial and condition. Each target-method matrix file contains the 15 source rows followed by the 15 target rows. The script also writes `features.csv`. Use a fresh output directory to keep earlier results.

## Rebuild the features from EDF

The optional reader is needed only for this step. The example assumes the [R repository's data directory](https://github.com/Yiming-S/DA4BCI/tree/main/data/MNE-eegbci-data/files/eegmmidb/1.0.0) is available at the path below. Adjust the path if your files are elsewhere.

```sh
Rscript --vanilla -e 'install.packages("edfReader", repos="https://cloud.r-project.org")'
Rscript --vanilla examples/eeg/tutorial.R --edf-dir data/MNE-eegbci-data/files/eegmmidb/1.0.0 --output eeg-from-edf
```

For a source archive, see the [download links and SHA-256 checksums](../../DATA.md). The directory must contain `S001/S001R04.edf`, `S001/S001R08.edf` and `S002/S002R04.edf`. The script reads local files only.

1. Take the first three seconds (480 samples at 160 Hz) of every T1 or T2 interval. Use FC3, FC4, C3, Cz, C4, CP3 and CP4 in that order.
2. Convert to microvolts, remove each channel's trial mean and apply a symmetric Hann window.
3. Divide the Fourier coefficients by 480 and sum their squared magnitudes within each band, including both endpoints. Take the natural logarithm of each sum.
4. Concatenate the seven values for 8–12 Hz and the seven for 13–30 Hz. For other datasets, adapt the event selection and trial-count checks in the [script](tutorial.R) and preserve the feature order across domains.

## Data credit

The included feature table was derived from Gerwin Schalk's [EEG Motor Movement/Imagery Dataset, version 1.0.0](https://doi.org/10.13026/C28G6P), hosted by [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/). The source data carry the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). The package's MIT license covers the code. See [Schalk et al., BCI2000 (2004)](https://pubmed.ncbi.nlm.nih.gov/15188875/) and [PhysioNet](https://doi.org/10.1038/s44360-026-00096-z).
