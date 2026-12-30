# EEG data and attribution

The package code is MIT licensed. The EEG recordings come from Gerwin Schalk's [EEG Motor Movement/Imagery Dataset, version 1.0.0 (2009)](https://doi.org/10.13026/C28G6P), distributed by [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/) under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). See the [BCI2000 paper](https://pubmed.ncbi.nlm.nih.gov/15188875/) and [PhysioNet resource paper](https://doi.org/10.1038/s44360-026-00096-z).

The Git checkout includes runs 01, 02, 04, 06, 08, 10, 12 and 14 for participants S001 and S002 under `data/MNE-eegbci-data/files/eegmmidb/1.0.0/`. Git source archives and the R package exclude these recordings. The [tutorial](https://github.com/Yiming-S/DA4BCI/blob/main/examples/eeg/README.md) explains how the derived feature table was calculated. Both language editions include the same 45 rows in their tutorial directories.

## Reproduce the EDF comparison from a source archive

Download the following files from PhysioNet and preserve the participant directories beneath `data/MNE-eegbci-data/files/eegmmidb/1.0.0/`. The checksums identify the inputs used in the cross-language comparison. The offline tutorial needs only the feature table.

| File | SHA-256 |
| --- | --- |
| [S001/S001R04.edf](https://physionet.org/files/eegmmidb/1.0.0/S001/S001R04.edf) | `3d161f88e1c00632585287d2ce584c2bc0f08862438eb255ea8723e00fac693d` |
| [S001/S001R08.edf](https://physionet.org/files/eegmmidb/1.0.0/S001/S001R08.edf) | `358fb5189220725141968ae285fbe9e3f36210b834ffba71d940af308e3aca68` |
| [S002/S002R04.edf](https://physionet.org/files/eegmmidb/1.0.0/S002/S002R04.edf) | `fcd37831378c411d50c223d97ffbc00949be2271d093f1d8e56bbe7c02bd1539` |
