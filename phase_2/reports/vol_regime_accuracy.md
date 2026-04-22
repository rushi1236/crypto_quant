# Volatility Regime Training Report
Generated: 2026-03-11 18:26:31

## Summary
- Selected features: realized_vol_20d, parkinson_vol, realized_vol_20d_lag5, realized_vol_10d, volume_volatility_60
- Sequence length: 30 days
- Best epoch: 35
- Saved model: /home/rushi/crypto/phase_2/models/vol_regime_lstm.pt
- Saved metadata: /home/rushi/crypto/phase_2/models/vol_regime_lstm_metadata.json
- train sequences: 9648
- val sequences: 4195
- test sequences: 4381
- holdout sequences: 4343

## Selected Feature Context
```text
              feature mi_score
     realized_vol_20d   1.0050
        parkinson_vol   0.7559
realized_vol_20d_lag5   0.6082
     realized_vol_10d   0.5033
 volume_volatility_60   0.3960
```
## Class Weights
```text
   state class_weight
 low_vol       0.6373
 med_vol       0.6700
high_vol       1.0753
   spike     120.6000
```
## Training History
```text
  epoch train_loss train_accuracy val_loss val_accuracy
 1.0000     1.0655         0.5419   0.2521       0.9306
 2.0000     0.6099         0.8468   0.1722       0.9373
 3.0000     0.4369         0.8985   0.1093       0.9623
 4.0000     0.3435         0.9038   0.1237       0.9535
 5.0000     0.2741         0.9204   0.1215       0.9573
 6.0000     0.2464         0.9236   0.0806       0.9666
 7.0000     0.2139         0.9313   0.1282       0.9559
 8.0000     0.1892         0.9383   0.0710       0.9692
 9.0000     0.1759         0.9353   0.0957       0.9614
10.0000     0.1601         0.9434   0.0786       0.9700
11.0000     0.1491         0.9452   0.0843       0.9669
12.0000     0.1524         0.9445   0.1052       0.9621
13.0000     0.1374         0.9498   0.0624       0.9728
14.0000     0.1470         0.9481   0.0700       0.9704
15.0000     0.1366         0.9533   0.0751       0.9697
16.0000     0.1324         0.9521   0.0657       0.9731
17.0000     0.1337         0.9510   0.1027       0.9619
18.0000     0.1638         0.9539   0.0585       0.9731
19.0000     0.1201         0.9561   0.0718       0.9676
20.0000     0.1152         0.9585   0.0736       0.9721
21.0000     0.1037         0.9596   0.0796       0.9709
22.0000     0.1043         0.9600   0.0668       0.9750
23.0000     0.1090         0.9610   0.0565       0.9754
24.0000     0.0962         0.9612   0.0557       0.9757
25.0000     0.0955         0.9634   0.0559       0.9762
26.0000     0.1277         0.9663   0.0679       0.9747
27.0000     0.0881         0.9652   0.0641       0.9743
28.0000     0.0956         0.9628   0.0630       0.9738
29.0000     0.0879         0.9646   0.0717       0.9716
30.0000     0.0875         0.9651   0.0626       0.9721
31.0000     0.0919         0.9695   0.0572       0.9778
32.0000     0.0790         0.9674   0.0539       0.9757
33.0000     0.0798         0.9684   0.0569       0.9752
34.0000     0.1059         0.9696   0.0511       0.9778
35.0000     0.0751         0.9720   0.0666       0.9793
36.0000     0.0654         0.9735   0.0622       0.9783
37.0000     0.0837         0.9696   0.0499       0.9766
38.0000     0.0718         0.9728   0.0525       0.9762
39.0000     0.0703         0.9724   0.0647       0.9771
40.0000     0.0719         0.9769   0.0637       0.9757
41.0000     0.0825         0.9726   0.0757       0.9700
42.0000     0.0706         0.9729   0.0596       0.9754
43.0000     0.0737         0.9742   0.0527       0.9766
44.0000     0.0702         0.9740   0.0643       0.9743
45.0000     0.0745         0.9735   0.0648       0.9743
```
## Train Metrics
- Loss: 0.0556
- Accuracy: 0.9790
- Transition accuracy: 0.9772
Confusion matrix:
```text
  actual low_vol med_vol high_vol spike
 low_vol    3659     126        0     0
 med_vol      27    3556       17     0
high_vol       0      33     2210     0
   spike       0       0        0    20
```
Precision / recall per class:
```text
       label precision recall f1-score   support
     low_vol    0.9927 0.9667   0.9795 3785.0000
     med_vol    0.9572 0.9878   0.9722 3600.0000
    high_vol    0.9924 0.9853   0.9888 2243.0000
       spike    1.0000 1.0000   1.0000   20.0000
    accuracy    0.9790 0.9790   0.9790    0.9790
   macro avg    0.9856 0.9849   0.9851 9648.0000
weighted avg    0.9794 0.9790   0.9790 9648.0000
```
Top attended lags:
```text
lag_days mean_attention
  0.0000         0.1869
  1.0000         0.1477
  2.0000         0.1179
  3.0000         0.0939
  4.0000         0.0743
  5.0000         0.0583
  6.0000         0.0453
 29.0000         0.0379
  7.0000         0.0351
  8.0000         0.0275
```
## Val Metrics
- Loss: 0.0666
- Accuracy: 0.9793
- Transition accuracy: 0.9818
Confusion matrix:
```text
  actual low_vol med_vol high_vol spike
 low_vol    3304      71        0     0
 med_vol      12     717        1     0
high_vol       0       3       87     0
   spike       0       0        0     0
```
Precision / recall per class:
```text
       label precision recall f1-score   support
     low_vol    0.9964 0.9790   0.9876 3375.0000
     med_vol    0.9064 0.9822   0.9428  730.0000
    high_vol    0.9886 0.9667   0.9775   90.0000
       spike    0.0000 0.0000   0.0000    0.0000
    accuracy    0.9793 0.9793   0.9793    0.9793
   macro avg    0.7229 0.7320   0.7270 4195.0000
weighted avg    0.9806 0.9793   0.9796 4195.0000
```
Top attended lags:
```text
lag_days mean_attention
  0.0000         0.1122
  1.0000         0.0993
  2.0000         0.0887
  3.0000         0.0791
  4.0000         0.0701
  5.0000         0.0614
  6.0000         0.0531
 29.0000         0.0523
  7.0000         0.0455
  8.0000         0.0387
```
## Test Metrics
- Loss: 0.1399
- Accuracy: 0.9578
- Transition accuracy: 0.9654
Confusion matrix:
```text
  actual low_vol med_vol high_vol spike
 low_vol    2628     109        0     0
 med_vol      14    1266       34     0
high_vol       0      28      302     0
   spike       0       0        0     0
```
Precision / recall per class:
```text
       label precision recall f1-score   support
     low_vol    0.9947 0.9602   0.9771 2737.0000
     med_vol    0.9024 0.9635   0.9319 1314.0000
    high_vol    0.8988 0.9152   0.9069  330.0000
       spike    0.0000 0.0000   0.0000    0.0000
    accuracy    0.9578 0.9578   0.9578    0.9578
   macro avg    0.6990 0.7097   0.7040 4381.0000
weighted avg    0.9598 0.9578   0.9583 4381.0000
```
Top attended lags:
```text
lag_days mean_attention
  0.0000         0.1495
  1.0000         0.1248
  2.0000         0.1058
  3.0000         0.0895
  4.0000         0.0750
  5.0000         0.0621
  6.0000         0.0509
  7.0000         0.0416
 29.0000         0.0407
  8.0000         0.0340
```
## Holdout Metrics
- Loss: 0.1658
- Accuracy: 0.9470
- Transition accuracy: 0.9607
Confusion matrix:
```text
  actual low_vol med_vol high_vol spike
 low_vol    2239     131        0     0
 med_vol      35    1552       47     0
high_vol       0      17      322     0
   spike       0       0        0     0
```
Precision / recall per class:
```text
       label precision recall f1-score   support
     low_vol    0.9846 0.9447   0.9643 2370.0000
     med_vol    0.9129 0.9498   0.9310 1634.0000
    high_vol    0.8726 0.9499   0.9096  339.0000
       spike    0.0000 0.0000   0.0000    0.0000
    accuracy    0.9470 0.9470   0.9470    0.9470
   macro avg    0.6925 0.7111   0.7012 4343.0000
weighted avg    0.9489 0.9470   0.9475 4343.0000
```
Top attended lags:
```text
lag_days mean_attention
  0.0000         0.1580
  1.0000         0.1310
  2.0000         0.1100
  3.0000         0.0919
  4.0000         0.0762
  5.0000         0.0623
  6.0000         0.0501
  7.0000         0.0400
 29.0000         0.0389
  8.0000         0.0320
```
