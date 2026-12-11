# Bidirectional LSTM

## Architecture

```
tokens (batch, up to 256)
  -> Embedding 30000 x 300, initialised from Google News Word2Vec
  -> Dropout 0.25
  -> Bidirectional LSTM, 1 layer, hidden size {HIDDEN} per direction
  -> mean pooling and max pooling over the time steps (padding masked out), concatenated
  -> Dropout {DROPOUT} -> Linear(4 x {HIDDEN}, 64) -> ReLU -> Dropout {DROPOUT} -> Linear(64, 1)
  -> sigmoid (inside BCEWithLogitsLoss)
```

The LSTM reads the review in both directions, so each position has context from the words before and after it. I pool over all time steps instead of taking only the last hidden state, because a review's opinion can show up anywhere and the final state of a 256 step sequence tends to forget the beginning. Mean pooling gives the overall tone and max pooling picks up strong single phrases like "waste of time".

Sequences are packed with `pack_padded_sequence`, so the LSTM doesn't run over the padding.

## Techniques applied

**Pretrained embeddings.** The embedding layer starts from the 300 dimensional Google News Word2Vec vectors loaded with Gensim. 91.8% of the vocabulary is covered; the rest start as small random vectors.

**Staged fine tuning of the embeddings.** The embeddings are frozen for the first epoch so the randomly initialised LSTM doesn't push large gradients into the pretrained vectors. From epoch 2 they are unfrozen and trained with a learning rate 10x lower than the rest of the network.

**Optimizer and learning rate schedule.** AdamW, with a one cycle schedule (warm up for the first 20% of steps, then cosine decay).

**Regularisation.** Dropout on the embeddings and in the classifier head, plus weight decay of 1e-4 on everything except the embeddings.

**Gradient clipping.** Gradient norm clipped at 1.0, which keeps LSTM training stable.

**Early stopping.** Validation accuracy is checked after every epoch. Training stops after 2 epochs without improvement and the best checkpoint is restored.

**Hyperparameter tuning.** Grid search over learning rate, hidden size and dropout on a 10,000 review subset (8 trials, 3 epochs each). The chosen learning rate was {LR}. See `results.md` for every trial.

**Truncation.** Reviews longer than 256 tokens keep the first 128 and the last 128 tokens, since people often sum up their opinion at the end.

## Files

- `results.md`: test metrics, training curve and tuning table
- `results.json`: the same numbers in raw form
- `tuning.json`: all tuning trials
- `config.json`: the final configuration used for training
