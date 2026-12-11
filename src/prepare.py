import argparse
import json
from pathlib import Path

import numpy as np

from data import build_vocab, encode, load_splits
from embeddings import build_matrix, find_word2vec, load_word2vec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/IMDB Dataset.csv")
    p.add_argument("--w2v", default="auto")
    p.add_argument("--out", default="cache")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--vocab-size", type=int, default=30000)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    train, val, test = load_splits(args.csv)
    vocab = build_vocab(train["tokens"], max_size=args.vocab_size)
    print(f"train {len(train)}  val {len(val)}  test {len(test)}  vocab {len(vocab)}")

    lens = train["tokens"].map(len)
    print(f"review length: median {int(lens.median())}, 90th pct {int(lens.quantile(0.9))}")

    arrays = {}
    for name, df in [("train", train), ("val", val), ("test", test)]:
        ids, lengths = encode(df["tokens"], vocab, args.max_len)
        arrays[f"{name}_ids"] = ids
        arrays[f"{name}_len"] = lengths
        arrays[f"{name}_y"] = df["label"].to_numpy()

    kv = load_word2vec(find_word2vec(args.w2v))
    matrix, coverage = build_matrix(vocab, kv)
    print(f"word2vec coverage of vocab: {coverage:.1%}")
    arrays["embeddings"] = matrix

    np.savez_compressed(out / "imdb.npz", **arrays)
    with open(out / "vocab.json", "w") as f:
        json.dump(vocab, f)
    with open(out / "prep_stats.json", "w") as f:
        json.dump({"train": len(train), "val": len(val), "test": len(test),
                   "vocab": len(vocab), "max_len": args.max_len,
                   "w2v_coverage": round(coverage, 4)}, f, indent=2)


if __name__ == "__main__":
    main()
