# FPFS-LNNR
Fuzzy Parameterized Fuzzy Soft Local-linear Nearest Neighbor Regressor (FPFS-LNNR) and its local-mean counterpart FPFS-kNNR

Citation: S. Memiş, 2027. Fuzzy parameterized fuzzy soft nearest neighbor regressions for significant wave height prediction: An interpretable instance-based alternative to deep learning, Ocean Engineering 376, 129791.
doi: https://doi.org/10.1016/j.oceaneng.2026.129791

## Abstract

Accurate short-term significant wave height (H<sub>s</sub>) forecasts are essential for maritime operations, yet deep networks often gain little over simpler models. This study introduces fuzzy parameterized fuzzy soft matrices (*fpfs*-matrices) to regression and proposes two instance-based nearest neighbor regressors, FPFS-kNNR and FPFS-LNNR. Predictors are weighted by fuzzy parameters (absolute correlations with the future wave height), analogs are retrieved under five pseudo-metrics over the *fpfs*-matrices space, and FPFS-LNNR fits a local linear model to them. The methods were benchmarked against eleven models, including random forest, gradient boosting, LSTM, TCN and conventional local-linear kNN regression, at six NDBC buoys for lead times of 1–24 h under a leakage-free chronological protocol (training 2018–2020, tuning 2021, testing 2022). FPFS-LNNR achieved the best average rank (2.10 among 13 models) and the highest mean skill over persistence (15.5%, against 13.5% for LSTM and 13.4% for TCN); with the six stations as independent blocks, however, its advantage over the strongest competitors was not statistically significant. Ablation shows that local-linear aggregation is the main source of accuracy, while the *fpfs*-matrix-based representation adds a small gain and a stable, transparent ranking of predictor relevance. With millisecond inference, the approach is an accurate, interpretable alternative to deep learning.

## Files

| File | Content |
|---|---|
| `FPFSLNNR.m` | FPFS-LNNR (local-linear aggregation) |
| `FPFSkNNR.m` | FPFS-kNNR (local-mean aggregation; the local-constant special case of FPFS-LNNR) |
| `Demo_WaveHeight.m` | 6-h-ahead wave height forecasts at NDBC buoy 46083 (Gulf of Alaska); reproduces the paper's results for this case |
| `Demo_General.m` | Use on a general regression data set (fuel consumption of cars, MATLAB's `carbig`) |
| `WaveHeight_46083_h6.mat` | Data of the wave height demo (22 predictors, target H<sub>s</sub>(t+6), 2018–2022) |

## Usage

Both regressors work on any regression data set: they only need a matrix of attributes (one row per object) and a vector of targets.

```matlab
yhat = FPFSLNNR(train, y, test);                        % default k = 50, lambda = 0.01, 'Pearson'
yhat = FPFSLNNR(train, y, test, k, lambda, corrname);
yhat = FPFSkNNR(train, y, test, k, corrname);           % default k = 5, 'Pearson'
[yhat, info] = FPFSLNNR(train, y, test, k, lambda);     % info.mu: fuzzy parameters (predictor relevance)
```

**Lazy learning.** FPFS-LNNR and FPFS-kNNR are lazy (instance-based) learners: there is no training phase and no iterative optimization. The training data are stored; the fuzzy parameters and the min-max constants are computed in closed form, and the local linear model of FPFS-LNNR is fitted to the neighbors of each query only when a prediction is requested. A new observation is incorporated simply by appending it to the training data.

**Hyperparameters.** `k` (neighborhood size), `lambda` (ridge parameter, > 0, FPFS-LNNR only) and `corrname` (`'Pearson'` or `'Spearman'`) are hyperparameters, as k in any kNN method; selecting them is not training. They can be used with their default values or selected on validation data that are kept separate from the test data, e.g. by cross-validation on the training set (optional part of `Demo_General.m`) or on a later validation period for time series (`Demo_WaveHeight.m`). If `k` and/or `lambda` are vectors, `FPFSLNNR` returns the predictions of all combinations in one call (`t x numel(k) x numel(lambda)`), and the cost of a whole k-grid is that of the largest neighborhood. `FPFSkNNR` likewise returns one column per `k`.
* FPFS-LNNR uses larger neighborhoods than FPFS-kNNR, because a local linear model is fitted to the neighbors (k = 200–6400 for the 30,000-sample buoy data sets in the paper).
* `FPFSLNNR` sets negative predictions to zero when all training targets are nonnegative (e.g. wave heights); this can be changed with the 7th input `nonneg`.
* The fuzzy parameters `info.mu` (absolute correlations of the attributes with the target) weight the attributes and give a transparent ranking of their relevance.

## Demos

`Demo_WaveHeight.m` reproduces the test-year (2022) RMSE values of the paper for station 46083 and a 6-h lead time with the hyperparameters selected on the 2021 validation year:

```
Model          RMSE (m)   Skill vs pers.
Persistence      0.5551                -
FPFS-kNNR        0.4998            10.0%
FPFS-LNNR        0.4860            12.5%
```

It also lists the fuzzy parameters of the 22 predictors and plots the forecasts during the October 2022 storm. Setting `doTuning = true` repeats the hyperparameter selection on the validation year.

`Demo_General.m` applies both regressors with their default hyperparameters to a random 80/20 split of the `carbig` data and prints the predictions and the fuzzy parameters of the attributes. Setting `doTuning = true` selects the hyperparameters by 5-fold cross-validation on the training set.

## Requirements

MATLAB with the Statistics and Machine Learning Toolbox (`corr`, `knnsearch`); tested with MATLAB R2024a.

## Data

The wave height demo uses hourly standard meteorological records of the U.S. National Data Buoy Center (https://www.ndbc.noaa.gov), which are in the public domain.

## BibTeX

```bibtex
@article{memics2027fuzzy,
  title={Fuzzy parameterized fuzzy soft nearest neighbor regressions for significant wave height prediction: An interpretable instance-based alternative to deep learning},
  author={Memi{\c{s}}, Samet},
  journal={Ocean Engineering},
  volume={376},
  pages={129791},
  year={2027},
  publisher={Elsevier},
  doi={10.1016/j.oceaneng.2026.129791}
}
```

## License

MIT License (see `LICENSE`).
