import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

PAD, UNK = 0, 1
TOKEN_RE = re.compile(r"[a-z0-9']+|[!?]")


def clean(text):
    text = re.sub(r"<br\s*/?>", " ", text.lower())
    return TOKEN_RE.findall(text)


def load_splits(csv_path, seed=42):
    df = pd.read_csv(csv_path)
    df["label"] = (df["sentiment"] == "positive").astype(int)
    df["tokens"] = df["review"].map(clean)
    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def build_vocab(token_lists, max_size=30000, min_freq=2):
    counts = Counter(t for toks in token_lists for t in toks)
    itos = ["<pad>", "<unk>"]
    itos += [w for w, c in counts.most_common(max_size - 2) if c >= min_freq]
    return {w: i for i, w in enumerate(itos)}


def encode(token_lists, vocab, max_len):
    ids = np.zeros((len(token_lists), max_len), dtype=np.int64)
    lengths = np.zeros(len(token_lists), dtype=np.int64)
    for i, toks in enumerate(token_lists):
        # long reviews keep the start and the end, where the verdict usually is
        if len(toks) > max_len:
            half = max_len // 2
            toks = toks[:half] + toks[-(max_len - half):]
        seq = [vocab.get(t, UNK) for t in toks]
        ids[i, :len(seq)] = seq
        lengths[i] = max(len(seq), 1)
    return ids, lengths


class ReviewDataset(Dataset):
    def __init__(self, ids, lengths, labels):
        self.ids = torch.from_numpy(ids)
        self.lengths = torch.from_numpy(lengths)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.lengths[i], self.labels[i]


def collate(batch):
    ids, lengths, labels = zip(*batch)
    lengths = torch.stack(lengths)
    width = int(lengths.max())
    return torch.stack(ids)[:, :width], lengths, torch.stack(labels)


def make_loader(ids, lengths, labels, batch_size, shuffle):
    return DataLoader(ReviewDataset(ids, lengths, labels), batch_size=batch_size,
                      shuffle=shuffle, collate_fn=collate)
