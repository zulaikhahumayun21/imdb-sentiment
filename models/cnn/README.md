# 1D CNN

## Architecture

```
tokens (batch, up to 256)
  -> Embedding 30000 x 300, initialised from Google News Word2Vec
  -> Dropout 0.25
  -> three parallel branches, kernel sizes 3, 4 and 5:
       Conv1d(300, {FILTERS}) -> BatchNorm1d -> ReLU -> global max pool over time
  -> concatenate (3 x {FILTERS} features)
  -> Dropout {DROPOUT} -> Linear(3 x {FILTERS}, 1)
```

This follows the idea from Kim (2014). Each filter slides over the review and acts like a detector for a short phrase of 3, 4 or 5 words. Global max pooling keeps the strongest match of each filter anywhere in the review, so the model learns which phrases matter without caring where they appear. Padded positions are masked before pooling.

Since there is no recurrence, every position is processed in parallel. This is by far the fastest of the four models to train.

## Techniques applied

**Pretrained embeddings.** Google News Word2Vec vectors (300 dimensions, through Gensim) initialise the embedding layer.

**Staged fine tuning of the embeddings.** Frozen for the first epoch, then trained at a 10x lower learning rate.

**Batch normalisation** after each convolution, which made training faster and less sensitive to the learning rate.

**Optimizer and schedule.** AdamW with a one cycle learning rate schedule.

**Regularisation.** Dropout 0.25 on embeddings and {DROPOUT} before the output layer, with weight decay 1e-4.

**Gradient clipping** at norm 1.0.

**Early stopping** on validation accuracy (patience 2).

**Hyperparameter tuning.** Grid search over learning rate, number of filters per kernel size and dropout on a 10,000 review subset (8 trials). The chosen learning rate was {LR}. See `results.md`.

## Files

- `results.md`: test metrics, training curve and tuning table
- `results.json`: raw numbers
- `tuning.json`: all tuning trials
- `config.json`: final configuration
