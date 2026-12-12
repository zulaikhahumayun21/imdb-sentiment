# Results: Bidirectional GRU

## Test set (5,000 held out reviews)

| Metric | Value |
|---|---|
| Accuracy | 0.9260 |
| Precision | 0.9267 |
| Recall | 0.9252 |
| F1 | 0.9259 |
| ROC AUC | 0.9771 |

Confusion matrix (rows = true, columns = predicted):

| | Pred negative | Pred positive |
|---|---|---|
| True negative | 2317 | 183 |
| True positive | 187 | 2313 |

Best validation accuracy: 0.9214  
Parameters: 9,363,137 (9,363,137 trainable at the end)  
Training time: 2.6 min

## Training history

| Epoch | Train loss | Val loss | Val accuracy |
|---|---|---|---|
| 1 | 0.4720 | 0.2936 | 0.8784 |
| 2 | 0.2736 | 0.2300 | 0.9034 |
| 3 | 0.1879 | 0.1945 | 0.9180 |
| 4 | 0.1256 | 0.2105 | 0.9214 |
| 5 | 0.0780 | 0.2472 | 0.9156 |
| 6 | 0.0487 | 0.2841 | 0.9130 |

## Hyperparameter search

Grid search on a 10,000 review training subset, 3 epochs per trial, scored on the validation set.

| Learning rate | dropout | hidden | Val accuracy |
|---|---|---|---|
| 0.003 | 0.3 | 128 | 0.8916 |
| 0.003 | 0.5 | 128 | 0.8908 |
| 0.003 | 0.5 | 64 | 0.8906 |
| 0.003 | 0.3 | 64 | 0.8900 |
| 0.001 | 0.3 | 128 | 0.8768 |
| 0.001 | 0.5 | 128 | 0.8702 |
| 0.001 | 0.3 | 64 | 0.8662 |
| 0.001 | 0.5 | 64 | 0.8600 |

## Final configuration

```json
{
  "model": "gru",
  "lr": 0.003,
  "weight_decay": 0.0001,
  "batch_size": 64,
  "epochs": 8,
  "patience": 2,
  "unfreeze_epoch": 2,
  "seed": 42,
  "model_kwargs": {
    "hidden": 128,
    "layers": 1,
    "dropout": 0.3,
    "bidirectional": true,
    "freeze": true
  }
}
```
