# Results: Transformer encoder

## Test set (5,000 held out reviews)

| Metric | Value |
|---|---|
| Accuracy | 0.9020 |
| Precision | 0.9007 |
| Recall | 0.9036 |
| F1 | 0.9022 |
| ROC AUC | 0.9630 |

Confusion matrix (rows = true, columns = predicted):

| | Pred negative | Pred positive |
|---|---|---|
| True negative | 2251 | 249 |
| True positive | 241 | 2259 |

Best validation accuracy: 0.9032  
Parameters: 9,171,393 (9,171,393 trainable at the end)  
Training time: 1.5 min

## Training history

| Epoch | Train loss | Val loss | Val accuracy |
|---|---|---|---|
| 1 | 0.5234 | 0.4022 | 0.8358 |
| 2 | 0.3225 | 0.2747 | 0.8842 |
| 3 | 0.2561 | 0.2579 | 0.8942 |
| 4 | 0.2036 | 0.2495 | 0.9032 |
| 5 | 0.1599 | 0.2708 | 0.8992 |
| 6 | 0.1252 | 0.2943 | 0.8984 |

## Hyperparameter search

Grid search on a 10,000 review training subset, 3 epochs per trial, scored on the validation set.

| Learning rate | dropout | layers | Val accuracy |
|---|---|---|---|
| 0.001 | 0.1 | 1 | 0.8648 |
| 0.001 | 0.1 | 2 | 0.8640 |
| 0.001 | 0.2 | 1 | 0.8622 |
| 0.001 | 0.2 | 2 | 0.8616 |
| 0.0003 | 0.1 | 2 | 0.8540 |
| 0.0003 | 0.1 | 1 | 0.8502 |
| 0.0003 | 0.2 | 2 | 0.8488 |
| 0.0003 | 0.2 | 1 | 0.8462 |

## Final configuration

```json
{
  "model": "transformer",
  "lr": 0.001,
  "weight_decay": 0.0001,
  "batch_size": 64,
  "epochs": 8,
  "patience": 2,
  "unfreeze_epoch": 2,
  "seed": 42,
  "model_kwargs": {
    "d_model": 128,
    "heads": 4,
    "layers": 1,
    "ff": 256,
    "dropout": 0.1,
    "freeze": true
  }
}
```
