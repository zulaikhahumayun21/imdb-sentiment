# Results: Bidirectional LSTM

## Test set (5,000 held out reviews)

| Metric | Value |
|---|---|
| Accuracy | 0.9216 |
| Precision | 0.9085 |
| Recall | 0.9376 |
| F1 | 0.9228 |
| ROC AUC | 0.9755 |

Confusion matrix (rows = true, columns = predicted):

| | Pred negative | Pred positive |
|---|---|---|
| True negative | 2264 | 236 |
| True positive | 156 | 2344 |

Best validation accuracy: 0.9204  
Parameters: 9,203,905 (9,203,905 trainable at the end)  
Training time: 1.6 min

## Training history

| Epoch | Train loss | Val loss | Val accuracy |
|---|---|---|---|
| 1 | 0.5070 | 0.4130 | 0.8148 |
| 2 | 0.2996 | 0.2418 | 0.9016 |
| 3 | 0.2020 | 0.2007 | 0.9204 |
| 4 | 0.1438 | 0.2121 | 0.9182 |
| 5 | 0.0967 | 0.2190 | 0.9182 |

## Hyperparameter search

Grid search on a 10,000 review training subset, 3 epochs per trial, scored on the validation set.

| Learning rate | dropout | hidden | Val accuracy |
|---|---|---|---|
| 0.003 | 0.3 | 64 | 0.8890 |
| 0.003 | 0.3 | 128 | 0.8850 |
| 0.003 | 0.5 | 64 | 0.8840 |
| 0.003 | 0.5 | 128 | 0.8822 |
| 0.001 | 0.3 | 128 | 0.8718 |
| 0.001 | 0.3 | 64 | 0.8698 |
| 0.001 | 0.5 | 128 | 0.8692 |
| 0.001 | 0.5 | 64 | 0.8538 |

## Final configuration

```json
{
  "model": "lstm",
  "lr": 0.003,
  "weight_decay": 0.0001,
  "batch_size": 64,
  "epochs": 8,
  "patience": 2,
  "unfreeze_epoch": 2,
  "seed": 42,
  "model_kwargs": {
    "hidden": 64,
    "layers": 1,
    "dropout": 0.3,
    "bidirectional": true,
    "freeze": true
  }
}
```
