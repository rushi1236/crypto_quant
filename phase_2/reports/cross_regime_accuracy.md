# Cross Regime Training Report
Generated: 2026-03-11 20:09:21

## Summary
- Selected features: rolling_correlation_to_btc_30d, rolling_beta_to_btc_60d, correlation_change_7d, average_pairwise_correlation
- Ticker universe (13): AAVE-USDT, ADA-USDT, ARB-USDT, AVAX-USDT, BNB-USDT, BTC-USDT, DOGE-USDT, ETH-USDT, LDO-USDT, LINK-USDT, SHIB-USDT, SOL-USDT, UNI-USDT
- Architecture: GraphConv(32) -> GraphConv(16) -> Dense(32) -> Dense(3)
- Edge threshold: 0.30
- Graph construction note: pairwise edges are approximated with abs cosine similarity over selected cross features because the stored pairwise correlation matrix is unavailable.
- Best epoch: 20
- Saved model: /home/rushi/crypto/phase_2/models/cross_regime_gnn.pt
- Saved metadata: /home/rushi/crypto/phase_2/models/cross_regime_gnn_metadata.json
- train graphs: 1037
- val graphs: 365
- test graphs: 366
- holdout graphs: 363

## Selected Feature Context
```text
                       feature
rolling_correlation_to_btc_30d
       rolling_beta_to_btc_60d
         correlation_change_7d
  average_pairwise_correlation
```
## Class Weights
```text
     state class_weight
 divergent       1.3244
   neutral       0.6818
convergent       1.2850
```
## Training History
```text
  epoch train_loss train_accuracy val_loss val_accuracy
 1.0000     1.0197         0.6066   0.9500       0.6685
 2.0000     0.5839         0.6876   0.5482       0.8877
 3.0000     0.3088         0.8669   0.2941       0.9205
 4.0000     0.2042         0.9180   0.1914       0.9616
 5.0000     0.1556         0.9364   0.1604       0.9534
 6.0000     0.1326         0.9421   0.1266       0.9699
 7.0000     0.1118         0.9643   0.1622       0.9397
 8.0000     0.1092         0.9566   0.1046       0.9671
 9.0000     0.0956         0.9634   0.0919       0.9699
10.0000     0.0823         0.9624   0.0939       0.9671
11.0000     0.0902         0.9595   0.0790       0.9726
12.0000     0.0788         0.9662   0.1185       0.9589
13.0000     0.0716         0.9711   0.0901       0.9616
14.0000     0.0775         0.9614   0.0822       0.9671
15.0000     0.0701         0.9769   0.1058       0.9589
16.0000     0.0787         0.9720   0.0749       0.9699
17.0000     0.0760         0.9720   0.0818       0.9699
18.0000     0.0819         0.9691   0.0825       0.9644
19.0000     0.0700         0.9691   0.1580       0.9260
20.0000     0.0803         0.9730   0.0649       0.9781
21.0000     0.0640         0.9691   0.0597       0.9753
22.0000     0.0640         0.9730   0.0550       0.9753
23.0000     0.0625         0.9691   0.1749       0.9205
24.0000     0.0682         0.9730   0.0918       0.9616
25.0000     0.0547         0.9788   0.0598       0.9753
26.0000     0.0562         0.9730   0.0674       0.9726
27.0000     0.0640         0.9730   0.0745       0.9699
28.0000     0.0546         0.9778   0.1284       0.9507
29.0000     0.0617         0.9730   0.0829       0.9671
30.0000     0.0573         0.9740   0.0541       0.9753
```
## Train Graph Structure
```text
mean_active_nodes min_active_nodes max_active_nodes mean_edge_density
           7.7329           4.0000          12.0000            0.7642
```
Node presence counts:
```text
   ticker presence_count
 ADA-USDT           1037
DOGE-USDT           1037
 ETH-USDT           1037
 BTC-USDT           1037
 SOL-USDT            813
LINK-USDT            544
 BNB-USDT            544
 UNI-USDT            460
AVAX-USDT            455
AAVE-USDT            447
SHIB-USDT            432
 LDO-USDT            176
 ARB-USDT              0
```
Top structural edges:
```text
 ticker_i  ticker_j mean_edge_weight edge_support
AAVE-USDT AVAX-USDT           0.8223     416.0000
AAVE-USDT  UNI-USDT           0.8132     414.0000
AAVE-USDT  LDO-USDT           0.8056     164.0000
 LDO-USDT  UNI-USDT           0.8012     165.0000
AVAX-USDT  SOL-USDT           0.7985     422.0000
LINK-USDT  UNI-USDT           0.7850     404.0000
AAVE-USDT  SOL-USDT           0.7791     392.0000
AVAX-USDT  UNI-USDT           0.7635     392.0000
 BNB-USDT  ETH-USDT           0.7600     453.0000
DOGE-USDT SHIB-USDT           0.7540     343.0000
```
## Val Graph Structure
```text
mean_active_nodes min_active_nodes max_active_nodes mean_edge_density
          11.3726           5.0000          13.0000            0.7247
```
Node presence counts:
```text
   ticker presence_count
 ADA-USDT            365
 SOL-USDT            365
 ETH-USDT            365
DOGE-USDT            365
 BTC-USDT            365
 LDO-USDT            304
 BNB-USDT            304
AVAX-USDT            304
AAVE-USDT            304
SHIB-USDT            304
LINK-USDT            304
 UNI-USDT            304
 ARB-USDT            198
```
Top structural edges:
```text
 ticker_i  ticker_j mean_edge_weight edge_support
 ARB-USDT  LDO-USDT           0.8153     179.0000
AAVE-USDT LINK-USDT           0.8113     246.0000
DOGE-USDT SHIB-USDT           0.7865     269.0000
AAVE-USDT  ARB-USDT           0.7840     140.0000
 BNB-USDT  ETH-USDT           0.7742     256.0000
AAVE-USDT AVAX-USDT           0.7702     268.0000
AAVE-USDT  UNI-USDT           0.7691     255.0000
 BNB-USDT SHIB-USDT           0.7639     257.0000
LINK-USDT  UNI-USDT           0.7616     264.0000
DOGE-USDT LINK-USDT           0.7572     266.0000
```
## Test Graph Structure
```text
mean_active_nodes min_active_nodes max_active_nodes mean_edge_density
          13.0000          13.0000          13.0000            0.7317
```
Node presence counts:
```text
   ticker presence_count
AAVE-USDT            366
 ADA-USDT            366
 ARB-USDT            366
AVAX-USDT            366
 BNB-USDT            366
 BTC-USDT            366
DOGE-USDT            366
 ETH-USDT            366
 LDO-USDT            366
LINK-USDT            366
SHIB-USDT            366
 SOL-USDT            366
 UNI-USDT            366
```
Top structural edges:
```text
 ticker_i  ticker_j mean_edge_weight edge_support
AVAX-USDT  SOL-USDT           0.8321     337.0000
 ARB-USDT  LDO-USDT           0.8186     332.0000
 ARB-USDT LINK-USDT           0.7705     320.0000
AAVE-USDT  LDO-USDT           0.7651     323.0000
DOGE-USDT SHIB-USDT           0.7630     321.0000
 ARB-USDT  UNI-USDT           0.7594     319.0000
AAVE-USDT  UNI-USDT           0.7489     295.0000
AVAX-USDT  UNI-USDT           0.7463     324.0000
AVAX-USDT  LDO-USDT           0.7386     286.0000
 ADA-USDT  ETH-USDT           0.7384     270.0000
```
## Holdout Graph Structure
```text
mean_active_nodes min_active_nodes max_active_nodes mean_edge_density
          13.0000          13.0000          13.0000            0.8284
```
Node presence counts:
```text
   ticker presence_count
AAVE-USDT            363
 ADA-USDT            363
 ARB-USDT            363
AVAX-USDT            363
 BNB-USDT            363
 BTC-USDT            363
DOGE-USDT            363
 ETH-USDT            363
 LDO-USDT            363
LINK-USDT            363
SHIB-USDT            363
 SOL-USDT            363
 UNI-USDT            363
```
Top structural edges:
```text
 ticker_i  ticker_j mean_edge_weight edge_support
 ARB-USDT AVAX-USDT           0.9566     362.0000
AVAX-USDT DOGE-USDT           0.9551     363.0000
AVAX-USDT LINK-USDT           0.9531     361.0000
DOGE-USDT LINK-USDT           0.9499     356.0000
 ARB-USDT DOGE-USDT           0.9486     359.0000
 ARB-USDT LINK-USDT           0.9434     362.0000
 LDO-USDT LINK-USDT           0.9422     359.0000
 ARB-USDT  UNI-USDT           0.9417     363.0000
AVAX-USDT  LDO-USDT           0.9352     357.0000
 ARB-USDT  LDO-USDT           0.9334     361.0000
```
## Train Metrics
- Loss: 0.0517
- Accuracy: 0.9826
- Transition accuracy: 0.9807
Confusion matrix:
```text
    actual divergent neutral convergent
 divergent       261       0          0
   neutral         6     492          9
convergent         0       3        266
```
Precision / recall per class:
```text
       label precision recall f1-score   support
   divergent    0.9775 1.0000   0.9886  261.0000
     neutral    0.9939 0.9704   0.9820  507.0000
  convergent    0.9673 0.9888   0.9779  269.0000
    accuracy    0.9826 0.9826   0.9826    0.9826
   macro avg    0.9796 0.9864   0.9829 1037.0000
weighted avg    0.9829 0.9826   0.9826 1037.0000
```
Top node importance:
```text
   ticker mean_node_score
 SOL-USDT          6.3747
 ADA-USDT          6.2405
DOGE-USDT          6.2393
 ETH-USDT          6.2244
 BTC-USDT          6.1157
 BNB-USDT          4.4857
LINK-USDT          4.4333
 UNI-USDT          4.3615
AVAX-USDT          4.3607
SHIB-USDT          4.3173
```
## Val Metrics
- Loss: 0.0649
- Accuracy: 0.9781
- Transition accuracy: 0.9725
Confusion matrix:
```text
    actual divergent neutral convergent
 divergent        75       4          0
   neutral         1     261          3
convergent         0       0         21
```
Precision / recall per class:
```text
       label precision recall f1-score  support
   divergent    0.9868 0.9494   0.9677  79.0000
     neutral    0.9849 0.9849   0.9849 265.0000
  convergent    0.8750 1.0000   0.9333  21.0000
    accuracy    0.9781 0.9781   0.9781   0.9781
   macro avg    0.9489 0.9781   0.9620 365.0000
weighted avg    0.9790 0.9781   0.9782 365.0000
```
Top node importance:
```text
   ticker mean_node_score
 ARB-USDT          5.3636
 BNB-USDT          4.9947
SHIB-USDT          4.9894
 UNI-USDT          4.9489
LINK-USDT          4.9464
AAVE-USDT          4.9416
AVAX-USDT          4.9191
DOGE-USDT          4.9167
 ETH-USDT          4.9163
 ADA-USDT          4.8496
```
## Test Metrics
- Loss: 0.2051
- Accuracy: 0.9317
- Transition accuracy: 0.9507
Confusion matrix:
```text
    actual divergent neutral convergent
 divergent        79      13          0
   neutral         5     231          6
convergent         0       1         31
```
Precision / recall per class:
```text
       label precision recall f1-score  support
   divergent    0.9405 0.8587   0.8977  92.0000
     neutral    0.9429 0.9545   0.9487 242.0000
  convergent    0.8378 0.9688   0.8986  32.0000
    accuracy    0.9317 0.9317   0.9317   0.9317
   macro avg    0.9071 0.9273   0.9150 366.0000
weighted avg    0.9331 0.9317   0.9315 366.0000
```
Top node importance:
```text
   ticker mean_node_score
 BNB-USDT          5.2164
 ETH-USDT          5.1893
 ARB-USDT          5.1762
AAVE-USDT          5.1730
 LDO-USDT          5.1720
 UNI-USDT          5.1538
LINK-USDT          5.1443
 SOL-USDT          5.1231
 ADA-USDT          5.1225
AVAX-USDT          5.1067
```
## Holdout Metrics
- Loss: 0.4630
- Accuracy: 0.8072
- Transition accuracy: 0.9061
Confusion matrix:
```text
    actual divergent neutral convergent
 divergent         0       0          0
   neutral         0     125          2
convergent         0      68        168
```
Precision / recall per class:
```text
       label precision recall f1-score  support
   divergent    0.0000 0.0000   0.0000   0.0000
     neutral    0.6477 0.9843   0.7812 127.0000
  convergent    0.9882 0.7119   0.8276 236.0000
    accuracy    0.8072 0.8072   0.8072   0.8072
   macro avg    0.5453 0.5654   0.5363 363.0000
weighted avg    0.8691 0.8072   0.8114 363.0000
```
Top node importance:
```text
   ticker mean_node_score
 BTC-USDT          4.6734
 SOL-USDT          4.6522
LINK-USDT          4.6521
 ETH-USDT          4.6510
DOGE-USDT          4.6475
 ARB-USDT          4.6472
 UNI-USDT          4.6466
AVAX-USDT          4.6459
AAVE-USDT          4.6457
 LDO-USDT          4.6456
```
