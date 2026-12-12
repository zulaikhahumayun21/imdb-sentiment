# IMDB Movie Review Sentiment Classification

Binary sentiment classification (positive / negative) on the [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews). I compare four architectures, all built on pretrained Word2Vec embeddings:

| Model | Folder |
|---|---|
| Bidirectional LSTM | [models/lstm](models/lstm) |
| Bidirectional GRU | [models/gru](models/gru) |
| 1D CNN | [models/cnn](models/cnn) |
| Transformer encoder | [models/transformer](models/transformer) |

Each folder has its own `README.md` (architecture and techniques) and `results.md` (test metrics, training curve, tuning table).

## Results

Test set of 5,000 reviews that were not used for training or model selection.

<!-- results -->
| Model | Test accuracy | F1 | ROC AUC | Train time (min) |
|---|---|---|---|---|
| [1D CNN](models/cnn) | 0.9192 | 0.9205 | 0.9740 | 2.9 |
| [Bidirectional LSTM](models/lstm) | 0.9216 | 0.9228 | 0.9755 | 1.6 |
| [Bidirectional GRU](models/gru) | 0.9260 | 0.9259 | 0.9771 | 2.6 |
| [Transformer encoder](models/transformer) | 0.9020 | 0.9022 | 0.9630 | 1.5 |
<!-- /results -->

Training times are on a Kaggle GPU.

### Observations

- The bidirectional GRU did best (92.6% accuracy), with the LSTM close behind (92.2%). Reading the review in both directions and pooling over every time step works well for long reviews.
- The GRU edged out the LSTM even with fewer gates. On a dataset this size, the LSTM's extra cell state didn't add anything.
- The 1D CNN came within 0.7 points of the GRU (91.9%). Short phrase detectors like "not worth" or "loved every" carry most of the signal in movie reviews.
- The Transformer was the weakest (90.2%). It is trained from scratch apart from the embeddings, and attention layers usually need more data than 40,000 reviews to beat recurrent models. In tuning, a second encoder layer gave no gain over one (86.4% vs 86.5% validation), which points the same way.
- Tuning mattered. For every model, the gap between the best and worst trial was 2 to 3.5 points of validation accuracy. A learning rate of 3e-3 won for all three non-Transformer models, and the lower dropout value was in every winning setting, although the dropout differences were small.

## Data

- 50,000 reviews, balanced between positive and negative.
- Stratified split: 40,000 train, 5,000 validation, 5,000 test (seed 42).
- Preprocessing: lowercase, remove `<br />` tags, tokenise into words, keeping `!` and `?` because they carry sentiment.
- Vocabulary: the 30,000 most frequent training tokens (min frequency 2). Everything else maps to `<unk>`.
- Reviews are cut to 256 tokens. Longer reviews keep the first 128 and last 128 tokens. The median review is 175 tokens.

## Pretrained embeddings

The embedding layer of every model is initialised with the 300 dimensional Google News Word2Vec vectors, loaded with Gensim (`KeyedVectors.load_word2vec_format`). A word is looked up as is, then capitalised, then upper case, since the Google News vocabulary is case sensitive. This covers 91.8% of the vocabulary. Words that are missing start as small random vectors and `<pad>` is all zeros.

## Optimisation techniques (shared by all models)

- **AdamW** optimiser with decoupled weight decay (1e-4)
- **One cycle learning rate schedule**: warm up for 20% of the steps, then cosine annealing
- **Gradient clipping** at norm 1.0
- **Dropout** on the embeddings and inside each model
- **Staged embedding fine tuning**: Word2Vec weights are frozen for epoch 1, then unfrozen with a learning rate 10x smaller than the rest of the network
- **Early stopping** on validation accuracy (patience 2), keeping the best checkpoint
- **Dynamic padding**: each batch is only padded to its longest review; RNNs use packed sequences
- Batch normalisation in the CNN, pre-LayerNorm in the Transformer

## Hyperparameter tuning

`src/tune.py` runs a grid search for each model on a 10,000 review training subset (3 epochs per trial), scored on the validation set. The best setting is written to `models/<name>/config.json`. That config is then trained on the full training set for up to 8 epochs. The search space is defined in `SEARCH` at the top of `tune.py`, and every trial is listed in each model's `results.md`.

## How to run

```bash
pip install -r requirements.txt
bash run_all.sh "path/to/IMDB Dataset.csv"
```

The script prepares the data, tunes and trains all four models, and writes the results files. Word2Vec is found automatically if the GoogleNews `.bin.gz` file is in `vectors/` or attached as a Kaggle dataset. Otherwise it is downloaded through `gensim.downloader` (about 1.7 GB, needs internet).

I ran it on Kaggle with a GPU. `kaggle_run.ipynb` is the notebook I used.

## Repository layout

```
src/
  data.py           cleaning, vocabulary, splits, data loaders
  embeddings.py     Word2Vec loading and embedding matrix
  models.py         LSTM / GRU, CNN and Transformer classifiers
  prepare.py        builds cache/imdb.npz
  train.py          training loop and evaluation
  tune.py           grid search
  make_results.py   writes results.md files and the table above
configs/            starting config for each model
models/<name>/      README, results, tuning trials, final config
run_all.sh
kaggle_run.ipynb
```
