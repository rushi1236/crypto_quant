# Trend Regime Training Report
Generated: 2026-03-11 19:02:15

## Summary
- Selected features: rate_of_change, close_normalized, return_skewness_30d, momentum_50d
- Sequence length: 60 days
- Architecture: LSTM(128) -> MultiHeadAttention(4) -> LSTM(64) -> Dense(32) -> Dense(5)
- Best epoch: 24
- Saved model: /home/rushi/crypto/phase_2/models/trend_regime_lstm.pt
- Saved metadata: /home/rushi/crypto/phase_2/models/trend_regime_lstm_metadata.json
- train sequences: 7300
- val sequences: 3305
- test sequences: 3601
- holdout sequences: 3563

## Selected Feature Context
```text
            feature mi_score
     rate_of_change   0.2590
   close_normalized   0.0767
return_skewness_30d   0.0640
       momentum_50d   0.0514
```
## Class Weights
```text
      state class_weight
strong_bear       1.0887
  weak_bear       0.5928
   sideways       0.7468
  weak_bull       1.2436
strong_bull       3.9782
```
## Training History
```text
  epoch train_loss train_accuracy val_loss val_accuracy
 1.0000     1.4951         0.2812   1.5458       0.2221
 2.0000     1.3749         0.3422   1.6880       0.1241
 3.0000     1.2831         0.3523   1.6660       0.2188
 4.0000     1.2259         0.3797   1.7604       0.1519
 5.0000     1.1399         0.4075   1.8055       0.1743
 6.0000     1.0700         0.4448   1.7945       0.2499
 7.0000     1.0061         0.4736   2.0133       0.1952
 8.0000     0.9508         0.4940   1.9763       0.2769
 9.0000     0.9179         0.5085   2.1116       0.2048
10.0000     0.8712         0.5412   2.1562       0.2136
11.0000     0.8513         0.5519   2.0191       0.2478
12.0000     0.8072         0.5725   2.1528       0.2560
13.0000     0.7420         0.6021   2.2959       0.2666
14.0000     0.7017         0.6273   2.5520       0.2545
15.0000     0.6676         0.6536   2.5493       0.2747
16.0000     0.6377         0.6721   2.6860       0.3014
17.0000     0.6049         0.6785   2.7009       0.2660
18.0000     0.5916         0.6960   3.0583       0.2366
19.0000     0.5753         0.7058   2.7334       0.2829
20.0000     0.5538         0.7210   2.9552       0.2908
21.0000     0.5202         0.7455   3.2403       0.2714
22.0000     0.5004         0.7590   3.0755       0.3123
23.0000     0.4810         0.7723   3.2509       0.2926
24.0000     0.4527         0.7796   3.2444       0.3328
25.0000     0.4612         0.7742   3.5431       0.2817
26.0000     0.4379         0.7885   3.7785       0.2917
27.0000     0.4324         0.7974   3.8883       0.3207
28.0000     0.4130         0.8107   3.8718       0.2908
29.0000     0.4264         0.8085   3.8905       0.2989
30.0000     0.3937         0.8159   3.7326       0.3204
31.0000     0.3988         0.8163   3.8589       0.2762
32.0000     0.3855         0.8216   3.9857       0.3192
33.0000     0.3664         0.8274   4.0829       0.3101
34.0000     0.3676         0.8344   4.3962       0.3204
```
## Train Metrics
- Loss: 0.3588
- Accuracy: 0.8501
- Transition accuracy: 0.9027
Confusion matrix:
```text
     actual strong_bear weak_bear sideways weak_bull strong_bull
strong_bear        1235        97        9         0           0
  weak_bear         188      1966      299         9           1
   sideways           8       153     1634       154           6
  weak_bull           0         1      114      1028          31
strong_bull           0         3        0        21         343
```
Precision / recall per class:
```text
       label precision recall f1-score   support
 strong_bear    0.8630 0.9210   0.8911 1341.0000
   weak_bear    0.8856 0.7982   0.8396 2463.0000
    sideways    0.7947 0.8358   0.8148 1955.0000
   weak_bull    0.8482 0.8756   0.8617 1174.0000
 strong_bull    0.9003 0.9346   0.9171  367.0000
    accuracy    0.8501 0.8501   0.8501    0.8501
   macro avg    0.8584 0.8730   0.8649 7300.0000
weighted avg    0.8518 0.8501   0.8499 7300.0000
```
Top attended lags:
```text
lag_days mean_attention
 59.0000         0.0429
 58.0000         0.0241
  0.0000         0.0212
 57.0000         0.0205
  1.0000         0.0199
 56.0000         0.0191
  2.0000         0.0190
 55.0000         0.0184
  3.0000         0.0184
  4.0000         0.0179
```
## Val Metrics
- Loss: 3.2444
- Accuracy: 0.3328
- Transition accuracy: 0.8928
Confusion matrix:
```text
     actual strong_bear weak_bear sideways weak_bull strong_bull
strong_bear          16        17       25        11           0
  weak_bear         222       546      466       170          15
   sideways          90       494      495       158          27
  weak_bull         103       223      101        39           2
strong_bull          29        39       13         0           4
```
Precision / recall per class:
```text
       label precision recall f1-score   support
 strong_bear    0.0348 0.2319   0.0605   69.0000
   weak_bear    0.4139 0.3848   0.3988 1419.0000
    sideways    0.4500 0.3916   0.4188 1264.0000
   weak_bull    0.1032 0.0833   0.0922  468.0000
 strong_bull    0.0833 0.0471   0.0602   85.0000
    accuracy    0.3328 0.3328   0.3328    0.3328
   macro avg    0.2170 0.2277   0.2061 3305.0000
weighted avg    0.3673 0.3328   0.3473 3305.0000
```
Top attended lags:
```text
lag_days mean_attention
 59.0000         0.0239
 58.0000         0.0218
 57.0000         0.0213
 56.0000         0.0209
 55.0000         0.0205
 54.0000         0.0199
  0.0000         0.0197
 53.0000         0.0194
  1.0000         0.0189
 52.0000         0.0189
```
## Test Metrics
- Loss: 4.1940
- Accuracy: 0.2460
- Transition accuracy: 0.8779
Confusion matrix:
```text
     actual strong_bear weak_bear sideways weak_bull strong_bull
strong_bear          62       178      137        57           5
  weak_bear         251       450      409        75          47
   sideways         344       520      368        73          48
  weak_bull         134       199       99         5           2
strong_bull          30        29       76         2           1
```
Precision / recall per class:
```text
       label precision recall f1-score   support
 strong_bear    0.0755 0.1412   0.0984  439.0000
   weak_bear    0.3270 0.3653   0.3451 1232.0000
    sideways    0.3379 0.2720   0.3014 1353.0000
   weak_bull    0.0236 0.0114   0.0154  439.0000
 strong_bull    0.0097 0.0072   0.0083  138.0000
    accuracy    0.2460 0.2460   0.2460    0.2460
   macro avg    0.1548 0.1594   0.1537 3601.0000
weighted avg    0.2513 0.2460   0.2455 3601.0000
```
Top attended lags:
```text
lag_days mean_attention
 59.0000         0.0366
 58.0000         0.0222
  0.0000         0.0205
  1.0000         0.0197
 57.0000         0.0192
  2.0000         0.0191
  3.0000         0.0186
  4.0000         0.0182
  5.0000         0.0179
 56.0000         0.0179
```
## Holdout Metrics
- Loss: 3.2462
- Accuracy: 0.2939
- Transition accuracy: 0.8806
Confusion matrix:
```text
     actual strong_bear weak_bear sideways weak_bull strong_bull
strong_bear          99       204      129        47          10
  weak_bear         311       579      338        95          35
   sideways         247       508      352        84          41
  weak_bull          80       137      225        17          25
strong_bull           0         0        0         0           0
```
Precision / recall per class:
```text
       label precision recall f1-score   support
 strong_bear    0.1343 0.2025   0.1615  489.0000
   weak_bear    0.4055 0.4264   0.4156 1358.0000
    sideways    0.3372 0.2857   0.3093 1232.0000
   weak_bull    0.0700 0.0351   0.0468  484.0000
 strong_bull    0.0000 0.0000   0.0000    0.0000
    accuracy    0.2939 0.2939   0.2939    0.2939
   macro avg    0.1894 0.1899   0.1866 3563.0000
weighted avg    0.2991 0.2939   0.2939 3563.0000
```
Top attended lags:
```text
lag_days mean_attention
 59.0000         0.0422
 58.0000         0.0225
 57.0000         0.0205
 56.0000         0.0198
 55.0000         0.0194
 54.0000         0.0190
  0.0000         0.0188
 53.0000         0.0186
 52.0000         0.0182
  1.0000         0.0180
```
