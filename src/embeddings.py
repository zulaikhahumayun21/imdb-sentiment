from pathlib import Path

import numpy as np
from gensim.models import KeyedVectors


def find_word2vec(path):
    if path != "auto":
        return path
    for pattern in ("vectors/*.bin*", "/kaggle/input/**/GoogleNews-vectors-negative300.bin*"):
        hits = sorted(Path("/").glob(pattern.lstrip("/")) if pattern.startswith("/") else Path(".").glob(pattern))
        if hits:
            return str(hits[0])
    import gensim.downloader as api
    print("downloading word2vec-google-news-300 (1.7 GB)")
    return api.load("word2vec-google-news-300", return_path=True)


def load_word2vec(path, limit=1_000_000):
    return KeyedVectors.load_word2vec_format(path, binary=True, limit=limit)


def build_matrix(vocab, kv, seed=42):
    rng = np.random.default_rng(seed)
    dim = kv.vector_size
    matrix = rng.normal(0, 0.1, (len(vocab), dim)).astype(np.float32)
    matrix[0] = 0
    found = 0
    for word, idx in vocab.items():
        for candidate in (word, word.capitalize(), word.upper()):
            if candidate in kv.key_to_index:
                matrix[idx] = kv[candidate]
                found += 1
                break
    return matrix, found / len(vocab)
