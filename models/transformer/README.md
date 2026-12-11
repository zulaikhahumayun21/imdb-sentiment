# Transformer encoder

## Architecture

```
tokens (batch, up to 256)
  -> Embedding 30000 x 300, initialised from Google News Word2Vec
  -> Linear(300, 128) projection
  -> + sinusoidal positional encoding
  -> Dropout {DROPOUT}
  -> {LAYERS} x TransformerEncoderLayer (d_model 128, 4 heads, feed forward 256, GELU, pre-LayerNorm)
  -> LayerNorm
  -> mean pooling over non padded tokens
  -> Linear(128, 1)
```

The model is a small encoder trained from scratch on top of the Word2Vec embeddings. Self attention lets every word look at every other word in the review, so it can link something like "not" to a word several positions later in one step, which an RNN has to carry through many time steps.

Attention itself has no notion of order, so sinusoidal positional encodings are added to the embeddings. The 300 dimensional vectors are projected down to 128 to keep the model small enough to train on a CPU. A padding mask stops attention from looking at padded positions, and the same mask is used for mean pooling.

I used pre-LayerNorm (`norm_first=True`), since it trains more stably than the original post-norm layout, especially without a long warm up.

## Techniques applied

**Pretrained embeddings.** Google News Word2Vec vectors through Gensim.

**Staged fine tuning of the embeddings.** Frozen for epoch 1, then trained at 10x lower learning rate.

**Learning rate warm up.** The one cycle schedule warms up over the first 20% of steps and then decays. Transformers are sensitive to large early updates, so the warm up matters more here than for the other models.

**Optimizer.** AdamW with weight decay 1e-4.

**Regularisation.** Dropout {DROPOUT} inside the attention and feed forward blocks and on the input.

**Gradient clipping** at norm 1.0.

**Early stopping** on validation accuracy (patience 2).

**Hyperparameter tuning.** Grid search over learning rate, number of encoder layers and dropout on a 10,000 review subset (8 trials). The chosen learning rate was {LR}. See `results.md`.

## Files

- `results.md`: test metrics, training curve and tuning table
- `results.json`: raw numbers
- `tuning.json`: all tuning trials
- `config.json`: final configuration
