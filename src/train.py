import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from data import make_loader
from models import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_cache(path, train_subset=None, seed=42):
    d = np.load(path)
    splits = {s: (d[f"{s}_ids"], d[f"{s}_len"], d[f"{s}_y"]) for s in ("train", "val", "test")}
    if train_subset:
        idx = np.random.default_rng(seed).permutation(len(splits["train"][2]))[:train_subset]
        splits["train"] = tuple(a[idx] for a in splits["train"])
    return splits, d["embeddings"]


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, labels = [], []
    for x, lengths, y in loader:
        probs.append(torch.sigmoid(model(x.to(DEVICE), lengths)).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def metrics(probs, labels):
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": round(accuracy_score(labels, preds), 4),
        "precision": round(precision_score(labels, preds), 4),
        "recall": round(recall_score(labels, preds), 4),
        "f1": round(f1_score(labels, preds), 4),
        "roc_auc": round(roc_auc_score(labels, probs), 4),
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
    }


def fit(model, train_loader, val_loader, lr, weight_decay, epochs, patience,
        unfreeze_epoch=None, log=print):
    loss_fn = nn.BCEWithLogitsLoss()
    embed = [model.embed.weight]
    rest = [p for n, p in model.named_parameters() if not n.startswith("embed.")]
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": weight_decay},
                             {"params": embed, "weight_decay": 0.0}], lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[lr, lr * 0.1], epochs=epochs, steps_per_epoch=len(train_loader), pct_start=0.2)

    best_acc, best_state, bad_epochs, history = 0.0, None, 0, []
    for epoch in range(1, epochs + 1):
        if unfreeze_epoch and epoch == unfreeze_epoch:
            model.embed.weight.requires_grad = True
            log("unfreezing embeddings")
        model.train()
        start, total, n = time.time(), 0.0, 0
        for x, lengths, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x, lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            total += loss.item() * len(y)
            n += len(y)

        probs, labels = predict(model, val_loader)
        val_loss = nn.functional.binary_cross_entropy(torch.tensor(probs), torch.tensor(labels)).item()
        val_acc = accuracy_score(labels, probs >= 0.5)
        history.append({"epoch": epoch, "train_loss": round(total / n, 4),
                        "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
                        "seconds": round(time.time() - start, 1)})
        log(f"epoch {epoch:2d}  train_loss {total / n:.4f}  val_loss {val_loss:.4f}  "
            f"val_acc {val_acc:.4f}  ({time.time() - start:.0f}s)")

        if val_acc > best_acc:
            best_acc, best_state, bad_epochs = val_acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    return best_acc, history


def run(cfg, cache="cache/imdb.npz", train_subset=None, log=print):
    set_seed(cfg.get("seed", 42))
    splits, weights = load_cache(cache, train_subset)
    bs = cfg.get("batch_size", 64)
    train_loader = make_loader(*splits["train"], bs, shuffle=True)
    val_loader = make_loader(*splits["val"], 256, shuffle=False)

    model = build_model(cfg["model"], weights, **cfg.get("model_kwargs", {})).to(DEVICE)
    best_val, history = fit(model, train_loader, val_loader, cfg["lr"], cfg.get("weight_decay", 1e-4),
                            cfg.get("epochs", 8), cfg.get("patience", 2), cfg.get("unfreeze_epoch"), log)
    return model, best_val, history, splits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", default="cache/imdb.npz")
    args = p.parse_args()

    print("device:", DEVICE)
    with open(args.config) as f:
        cfg = json.load(f)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model, best_val, history, splits = run(cfg, args.cache)
    test_loader = make_loader(*splits["test"], 256, shuffle=False)
    test = metrics(*predict(model, test_loader))
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    result = {"config": cfg, "best_val_accuracy": round(best_val, 4), "test": test,
              "parameters": params, "trainable_parameters": trainable,
              "train_minutes": round((time.time() - t0) / 60, 1), "history": history}
    with open(out / "results.json", "w") as f:
        json.dump(result, f, indent=2)
    torch.save(model.state_dict(), out / "model.pt")
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    main()
