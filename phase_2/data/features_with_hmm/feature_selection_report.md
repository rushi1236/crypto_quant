# Feature Selection Report
Generated: 2026-03-11 17:33:53

## Summary
- vol: 5 selected from 21 usable candidates
- trend: 4 selected from 9 usable candidates
- cross: 4 selected from 4 usable candidates

## Vol Features
- Selection method: mutual_information + correlation_threshold_0.9
- Target column: vol_regime_label
- Selected features: realized_vol_20d, parkinson_vol, realized_vol_20d_lag5, realized_vol_10d, volume_volatility_60

Excluded candidates:
- None

Mutual information ranking:
```text
              feature mi_score
     realized_vol_20d   1.0050
realized_vol_20d_lag1   0.9074
        parkinson_vol   0.7559
     garman_klass_vol   0.6661
realized_vol_20d_lag5   0.6082
     realized_vol_10d   0.5033
 volume_volatility_60   0.3960
     realized_vol_60d   0.3914
 volume_volatility_20   0.3505
        vol_of_vol_10   0.2845
             bb_width   0.2836
      realized_vol_5d   0.2657
 volume_volatility_10   0.2214
         vol_of_vol_5   0.1902
           atr_values   0.1831
        vol_of_vol_20   0.1816
  volume_volatility_5   0.1445
        vol_of_vol_60   0.1132
      returns_squared   0.0731
  return_kurtosis_30d   0.0593
  return_skewness_30d   0.0513
```
Dropped due to correlation threshold:
```text
      dropped_feature     kept_feature correlation
realized_vol_20d_lag1 realized_vol_20d      0.9785
     garman_klass_vol    parkinson_vol      0.9295
```

Selected-feature correlation matrix:
```text
              feature realized_vol_20d parkinson_vol realized_vol_20d_lag5 realized_vol_10d volume_volatility_60
     realized_vol_20d           1.0000        0.2154                0.8592           0.8315               0.1462
        parkinson_vol           0.2154        1.0000                0.1715           0.1761               0.0041
realized_vol_20d_lag5           0.8592        0.1715                1.0000           0.5852               0.1522
     realized_vol_10d           0.8315        0.1761                0.5852           1.0000               0.1151
 volume_volatility_60           0.1462        0.0041                0.1522           0.1151               1.0000
```

## Trend Features
- Selection method: mutual_information + correlation_threshold_0.9
- Target column: trend_regime_label
- Selected features: rate_of_change, close_normalized, return_skewness_30d, momentum_50d

Excluded candidates:
- None

Mutual information ranking:
```text
                feature mi_score
         rate_of_change   0.2590
       close_normalized   0.0767
    return_skewness_30d   0.0640
           momentum_50d   0.0514
           momentum_20d   0.0351
      momentum_20d_lag1   0.0338
linear_regression_slope   0.0210
      volume_normalized   0.0031
          volume_change   0.0031
```
Dropped due to correlation threshold:
```text
  dropped_feature kept_feature correlation
momentum_20d_lag1 momentum_20d      0.9531
```

Selected-feature correlation matrix:
```text
            feature rate_of_change close_normalized return_skewness_30d momentum_50d
     rate_of_change         1.0000           0.0659              0.0279       0.0464
   close_normalized         0.0659           1.0000              0.2570       0.4834
return_skewness_30d         0.0279           0.2570              1.0000       0.3625
       momentum_50d         0.0464           0.4834              0.3625       1.0000
```

## Cross Features
- Selection method: use_all_cross_asset_features
- Note: Cross-sectional features define the regime, no selection needed
- Selected features: rolling_correlation_to_btc_30d, rolling_beta_to_btc_60d, correlation_change_7d, average_pairwise_correlation

Excluded candidates:
- pca_pc1_explained_variance: all_nan

Dropped due to correlation threshold:
- None

Selected-feature correlation matrix:
```text
                       feature rolling_correlation_to_btc_30d rolling_beta_to_btc_60d correlation_change_7d average_pairwise_correlation
rolling_correlation_to_btc_30d                         1.0000                  0.2800                0.1867                       0.5598
       rolling_beta_to_btc_60d                         0.2800                  1.0000                0.0056                       0.3736
         correlation_change_7d                         0.1867                  0.0056                1.0000                       0.0661
  average_pairwise_correlation                         0.5598                  0.3736                0.0661                       1.0000
```

