# Leaf chlorophyll from four reflectance bands

Predict total leaf chlorophyll per unit leaf area (µg/cm²). Measure mean reflectance fractions at 550, 670, 720 and 800 nm, each within ±5 nm. The included calibration model uses 339 leaves from LOPEX and ANGERS. For a different instrument, crop or backing, evaluate absolute error against independent chemical assays before interpreting concentrations. SPAD units and canopy reflectance require separate calibrations.

## Run locally

```bash
genoeffects example --profile physiology --directory demo
genoeffects leaf-chlorophyll predict --input demo/leaf-chlorophyll/target.tsv --geometry free-leaf --model demo/leaf-chlorophyll/reference.json --output predictions.tsv
genoeffects leaf-chlorophyll train --input my_calibration.tsv --geometry white-backed --output fitted.json
genoeffects leaf-chlorophyll predict --input my_target.tsv --geometry white-backed --model fitted.json --output my_predictions.tsv
```

The workstation download contains the same program. Substitute `python leaf_chlorophyll.py` for `genoeffects leaf-chlorophyll` with NumPy installed. For prediction supply a unique `id` and four columns `G R RE N`. For training add `study species observed`. Use tab-separated UTF-8 files, optionally gzip-compressed. Train with at least three species; their independent diversity determines how informative validation is. For a single crop with prior matched instrument measurements use --selection fixed-NDRE. This fits an intercept and slope with equal weight per declared study, then species; it accepts one species and requires three measured leaves and nonconstant NDRE. For a time-transfer comparison, declare measurement campaigns as the study and use only earlier dates. `free-leaf` denotes measurements comparable to the unbacked training protocol. A white backing may return transmitted light to the detector. With mismatched or unknown measurement geometry the command requires an explicit `--exploratory` selection and marks every output row. Matching broad geometry alone does not establish calibration across instruments.

## Selection and output

Each training fold removes one species from every study. Fit with equal study weight, equal species weight within study and equal leaf weight within each species. Four models use NDRE = (N−RE)/(N+RE), CIre = N/RE−1, or ordinary/ridge regression on NDVI, NDRE and GNDVI. NDVI = (N−R)/(N+R) and GNDVI = (N−G)/(N+G). Ridge uses a fixed penalty of 0.1 after weighted standardisation and an unpenalised intercept. Test inputs never determine the model. Each candidate has a second version which clips each index to its own training range. Enable that candidate only when its paired reduction in mean squared error across held-out species exceeds one standard error. From the eligible models select the simplest within one paired standard error of the minimum. This is a selection heuristic. A model trained on your own data includes fold losses, tested alternatives, coefficients and fitting ranges. The distributed calibration contains its prediction parameters.

`selected` is the frozen prediction. `outside_selected` counts indices beyond their fitted limits before clipping. All predictions retain their units and the measurement geometry. A valid rare extreme is preserved in the input. The reference is a calibration for non-white-backed leaf spectra.

Training references: [LOPEX93 and ANGERS spectral data](https://jbferet.gitlab.io/prospect/). Independent white-backed measurements and protocol: [Jiang et al. (2018)](https://doi.org/10.1186/s13007-018-0291-x).
