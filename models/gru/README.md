# Bidirectional GRU

## Architecture

```
tokens (batch, up to 256)
  -> Embedding 30000 x 300, initialised from Google News Word2Vec
  -> Dropout 0.25
  -> Bidirectional GRU, 1 layer, hidden size {HIDDEN} per direction
  -> mean pooling and max pooling over the time steps (padding masked out), concatenated
  -> Dropout {DROPOUT} -> Linear(4 x {HIDDEN}, 64) -> ReLU -> Dropout {DROPOUT} -> Linear(64, 1)
```

The structure is the same as the LSTM model, so the two can be compared directly. The difference is the recurrent cell: a GRU has two gates (reset and update) instead of the LSTM's three, and no separate cell state. That means about 25% fewer recurrent parameters and faster training, and on sentiment tasks it often does as well as an LSTM.

Padding is skipped with `pack_padded_sequence`, and pooling ignores padded positions.

## Techniques applied

**Pretrained embeddings.** The embedding layer starts from the 300 dimensional Google News Word2Vec vectors (Gensim), which cover 91.8% of the vocabulary.

**Staged fine tuning of the embeddings.** The embeddings are frozen for epoch 1, then unfrozen with a learning rate 10x lower than the rest of the model.

**Optimizer and schedule.** AdamW with a one cycle learning rate schedule.

**Regularisation.** Dropout on the embeddings and in the head, and weight decay of 1e-4.

**Gradient clipping** at norm 1.0.

**Early stopping** on validation accuracy (patience 2), restoring the best weights.

**Hyperparameter tuning.** Grid search over learning rate, hidden size and dropout on a 10,000 review subset (8 trials, 3 epochs each). The chosen learning rate was {LR}. The full table is in `results.md`.

## Files

- `results.md`: test metrics, training curve and tuning table
- `results.json`: raw numbers
- `tuning.json`: all tuning trials
- `config.json`: final configuration
