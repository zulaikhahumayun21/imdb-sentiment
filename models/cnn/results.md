# Results: 1D CNN

## Test set (5,000 held out reviews)

| Metric | Value |
|---|---|
| Accuracy | 0.9192 |
| Precision | 0.9059 |
| Recall | 0.9356 |
| F1 | 0.9205 |
| ROC AUC | 0.9740 |

Confusion matrix (rows = true, columns = predicted):

| | Pred negative | Pred positive |
|---|---|---|
| True negative | 2257 | 243 |
| True positive | 161 | 2339 |

Best validation accuracy: 0.9150  
Parameters: 9,722,401 (9,722,401 trainable at the end)  
Training time: 2.9 min

## Training history

| Epoch | Train loss | Val loss | Val accuracy |
|---|---|---|---|
| 1 | 0.5016 | 0.3208 | 0.8630 |
| 2 | 0.3858 | 0.2725 | 0.8824 |
| 3 | 0.2776 | 0.2600 | 0.8910 |
| 4 | 0.2015 | 0.2122 | 0.9148 |
| 5 | 0.1360 | 0.2227 | 0.9150 |
| 6 | 0.0857 | 0.2289 | 0.9130 |
| 7 | 0.0587 | 0.2370 | 0.9146 |

## Hyperparameter search

Grid search on a 10,000 review training subset, 3 epochs per trial, scored on the validation set.

| Learning rate | dropout | filters | Val accuracy |
|---|---|---|---|
| 0.003 | 0.3 | 200 | 0.8838 |
| 0.001 | 0.3 | 200 | 0.8802 |
| 0.003 | 0.3 | 100 | 0.8800 |
| 0.003 | 0.5 | 200 | 0.8772 |
| 0.001 | 0.3 | 100 | 0.8746 |
| 0.001 | 0.5 | 200 | 0.8722 |
| 0.003 | 0.5 | 100 | 0.8696 |
| 0.001 | 0.5 | 100 | 0.8646 |

## Final configuration

```json
{
  "model": "cnn",
  "lr": 0.003,
  "weight_decay": 0.0001,
  "batch_size": 64,
  "epochs": 8,
  "patience": 2,
  "unfreeze_epoch": 2,
  "seed": 42,
  "model_kwargs": {
    "filters": 200,
    "kernel_sizes": [
      3,
      4,
      5
    ],
    "dropout": 0.3,
    "freeze": true
  }
}
```
