import argparse
import itertools
import json
from pathlib import Path

from train import run

SEARCH = {
    "cnn": {
        "lr": [1e-3, 3e-3],
        "model_kwargs.filters": [100, 200],
        "model_kwargs.dropout": [0.3, 0.5],
    },
    "lstm": {
        "lr": [1e-3, 3e-3],
        "model_kwargs.hidden": [64, 128],
        "model_kwargs.dropout": [0.3, 0.5],
    },
    "gru": {
        "lr": [1e-3, 3e-3],
        "model_kwargs.hidden": [64, 128],
        "model_kwargs.dropout": [0.3, 0.5],
    },
    "transformer": {
        "lr": [3e-4, 1e-3],
        "model_kwargs.layers": [1, 2],
        "model_kwargs.dropout": [0.1, 0.2],
    },
}


def expand(base, grid):
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        cfg = json.loads(json.dumps(base))
        for k, v in zip(keys, values):
            if k.startswith("model_kwargs."):
                cfg["model_kwargs"][k.split(".", 1)[1]] = v
            else:
                cfg[k] = v
        yield cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--subset", type=int, default=10000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--config-out", help="where to write the base config updated with the best trial")
    p.add_argument("--cache", default="cache/imdb.npz")
    args = p.parse_args()
    with open(args.base) as f:
        base = json.load(f)
    final = json.loads(json.dumps(base))
    base.update(epochs=args.epochs, patience=args.epochs)

    trials = []
    for i, cfg in enumerate(expand(base, SEARCH[args.model]), 1):
        print(f"trial {i}: lr={cfg['lr']} {cfg['model_kwargs']}", flush=True)
        _, val_acc, history, _ = run(cfg, args.cache, train_subset=args.subset,
                                     log=lambda s: print("  " + s, flush=True))
        trials.append({"lr": cfg["lr"], "model_kwargs": cfg["model_kwargs"],
                       "val_accuracy": round(val_acc, 4)})

    trials.sort(key=lambda t: -t["val_accuracy"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"subset": args.subset, "epochs": args.epochs, "trials": trials}, f, indent=2)
    print("best:", trials[0])

    if args.config_out:
        final["lr"] = trials[0]["lr"]
        final["model_kwargs"] = trials[0]["model_kwargs"]
        with open(args.config_out, "w") as f:
            json.dump(final, f, indent=2)


if __name__ == "__main__":
    main()
