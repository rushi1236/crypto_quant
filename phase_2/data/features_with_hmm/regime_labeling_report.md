# Regime Labeling Report
Generated: 2026-03-10 14:33:28

## Summary
- train: 10700 rows, 2020-01-01 to 2022-12-31
- val: 4631 rows, 2023-01-01 to 2023-12-31
- test: 4758 rows, 2024-01-01 to 2024-12-31
- holdout: 4720 rows, 2025-01-01 to 2025-12-30
- Total rows labeled: 24809
- Vol HMM convergence: yes (36 iterations)
- Trend HMM convergence: yes (82 iterations)

## Vol Regime
State distribution (train):
- low: 38.35%
- med: 36.89%
- high: 24.57%
- spike: 0.19%
Mean realized_vol_20d by state (train):
```text
vol_regime_label mean_realized_vol_20d
             low                 0.639
             med                 1.062
            high                 1.909
           spike                 7.500
```
Transition matrix:
```text
state   low   med  high spike
  low 0.977 0.022 0.001 0.000
  med 0.026 0.954 0.020 0.000
 high 0.000 0.033 0.967 0.000
spike 0.000 0.000 0.050 0.950
```
Example BTC regime sequence (2024-01-01 to 2024-01-31):
```text
      date   ticker vol_regime_label
2024-01-01 BTC-USDT                0
2024-01-02 BTC-USDT                0
2024-01-03 BTC-USDT                0
2024-01-04 BTC-USDT                0
2024-01-05 BTC-USDT                0
2024-01-06 BTC-USDT                0
2024-01-07 BTC-USDT                0
2024-01-08 BTC-USDT                0
2024-01-09 BTC-USDT                0
2024-01-10 BTC-USDT                0
2024-01-11 BTC-USDT                0
2024-01-12 BTC-USDT                0
2024-01-13 BTC-USDT                0
2024-01-14 BTC-USDT                0
2024-01-15 BTC-USDT                0
2024-01-16 BTC-USDT                0
2024-01-17 BTC-USDT                0
2024-01-18 BTC-USDT                0
2024-01-19 BTC-USDT                0
2024-01-20 BTC-USDT                0
2024-01-21 BTC-USDT                0
2024-01-22 BTC-USDT                0
2024-01-23 BTC-USDT                0
2024-01-24 BTC-USDT                0
2024-01-25 BTC-USDT                0
2024-01-26 BTC-USDT                0
2024-01-27 BTC-USDT                0
2024-01-28 BTC-USDT                0
2024-01-29 BTC-USDT                0
2024-01-30 BTC-USDT                0
2024-01-31 BTC-USDT                0
```
## Trend Regime
State distribution (train):
- strong_bear: 18.38%
- weak_bear: 30.15%
- sideways: 25.75%
- weak_bull: 18.63%
- strong_bull: 7.09%
Mean forward_30d_return by state (train):
```text
trend_regime_label mean_forward_30d_return
       strong_bear                  -0.351
         weak_bear                  -0.116
          sideways                   0.096
         weak_bull                   0.436
       strong_bull                   2.151
```
Transition matrix:
```text
      state strong_bear weak_bear sideways weak_bull strong_bull
strong_bear       0.945     0.055    0.000     0.000       0.000
  weak_bear       0.033     0.918    0.046     0.003       0.000
   sideways       0.001     0.058    0.905     0.036       0.000
  weak_bull       0.000     0.002    0.054     0.930       0.013
strong_bull       0.000     0.000    0.000     0.034       0.966
```
Example BTC regime sequence (2024-01-01 to 2024-01-31):
```text
      date   ticker trend_regime_label
2024-01-01 BTC-USDT                  2
2024-01-02 BTC-USDT                  2
2024-01-03 BTC-USDT                  2
2024-01-04 BTC-USDT                  2
2024-01-05 BTC-USDT                  2
2024-01-06 BTC-USDT                  2
2024-01-07 BTC-USDT                  2
2024-01-08 BTC-USDT                  2
2024-01-09 BTC-USDT                  2
2024-01-10 BTC-USDT                  2
2024-01-11 BTC-USDT                  2
2024-01-12 BTC-USDT                  2
2024-01-13 BTC-USDT                  2
2024-01-14 BTC-USDT                  2
2024-01-15 BTC-USDT                  2
2024-01-16 BTC-USDT                  2
2024-01-17 BTC-USDT                  2
2024-01-18 BTC-USDT                  3
2024-01-19 BTC-USDT                  3
2024-01-20 BTC-USDT                  3
2024-01-21 BTC-USDT                  3
2024-01-22 BTC-USDT                  3
2024-01-23 BTC-USDT                  3
2024-01-24 BTC-USDT                  3
2024-01-25 BTC-USDT                  3
2024-01-26 BTC-USDT                  3
2024-01-27 BTC-USDT                  3
2024-01-28 BTC-USDT                  3
2024-01-29 BTC-USDT                  3
2024-01-30 BTC-USDT                  3
2024-01-31 BTC-USDT                  3
```
## Cross Regime
State distribution (train):
- divergent: 24.19%
- neutral: 51.24%
- convergent: 24.58%
- Percentile thresholds: p25=0.5578, p75=0.7872
PCA validation by state (train):
```text
cross_regime_label mean_pc1_explained_variance
         divergent                         nan
           neutral                         nan
        convergent                         nan
```
Example daily regime sequence (2024-01-01 to 2024-01-31):
```text
      date cross_regime_label
2024-01-01                  0
2024-01-02                  0
2024-01-03                  0
2024-01-04                  0
2024-01-05                  0
2024-01-06                  0
2024-01-07                  0
2024-01-08                  0
2024-01-09                  0
2024-01-10                  0
2024-01-11                  0
2024-01-12                  0
2024-01-13                  0
2024-01-14                  0
2024-01-15                  0
2024-01-16                  0
2024-01-17                  0
2024-01-18                  0
2024-01-19                  0
2024-01-20                  0
2024-01-21                  0
2024-01-22                  0
2024-01-23                  0
2024-01-24                  0
2024-01-25                  1
2024-01-26                  1
2024-01-27                  1
2024-01-28                  1
2024-01-29                  1
2024-01-30                  1
2024-01-31                  1
```
## Validation Checks
- WARNING: Sideways trend state mean forward return is not centered near zero.
- WARNING: Cross-regime PCA validation is unavailable because pca_pc1_explained_variance is all NaN.
