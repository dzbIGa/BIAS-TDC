# Release notes v2.2.0

## Added

- Component-level ablation package supporting manuscript Table 10 for GA, PSO, WOA, CSO, blockchain, and AI.
- Ten-seed one-versus-rest ROC/AUC data and aggregate confusion matrices supporting Figure 3.
- Publication-readable vertical Figure 3 and component source images.
- Automated checks for Table 10, Table 11, AUC summaries, and key confusion-matrix values.

## Changed

- Renumbered the controlled baseline comparison from Table 10 to Table 11 throughout the repository.
- Renamed baseline source files accordingly.
- Expanded the manuscript-data crosswalk, Data Availability template, Zenodo metadata, citation file, and root README.
- Moved package verification to `09_verification` to accommodate the new analysis directories.

## Methodological disclosure

The original executable author BIAS/TDC training code was unavailable. Repeated-run, ablation, multiclass diagnostic, and inference outputs are explicitly identified as results from a reconstructed reproducible reference implementation.

## Zenodo versioning

Publish v2.2.0 using the **New version** function on the existing Zenodo v2.1.0 record (DOI 10.5281/zenodo.20726958). The new version will receive its own version-specific DOI while remaining linked to the record's version chain.
