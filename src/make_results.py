import json
import sys
from pathlib import Path

NAMES = {"lstm": "Bidirectional LSTM", "gru": "Bidirectional GRU",
         "cnn": "1D CNN", "transformer": "Transformer encoder"}
LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
          "f1": "F1", "roc_auc": "ROC AUC"}


def write_results(model_dir):
    model_dir = Path(model_dir)
    name = model_dir.name
    r = json.loads((model_dir / "results.json").read_text())
    t = r["test"]
    tn, fp = t["confusion_matrix"][0]
    fn, tp = t["confusion_matrix"][1]

    lines = [f"# Results: {NAMES[name]}", "",
             "## Test set (5,000 held out reviews)", "",
             "| Metric | Value |", "|---|---|"]
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        lines.append(f"| {LABELS[k]} | {t[k]:.4f} |")
    lines += ["", "Confusion matrix (rows = true, columns = predicted):", "",
              "| | Pred negative | Pred positive |", "|---|---|---|",
              f"| True negative | {tn} | {fp} |", f"| True positive | {fn} | {tp} |", "",
              f"Best validation accuracy: {r['best_val_accuracy']:.4f}  ",
              f"Parameters: {r['parameters']:,} ({r['trainable_parameters']:,} trainable at the end)  ",
              f"Training time: {r['train_minutes']} min", "",
              "## Training history", "",
              "| Epoch | Train loss | Val loss | Val accuracy |", "|---|---|---|---|"]
    for h in r["history"]:
        lines.append(f"| {h['epoch']} | {h['train_loss']:.4f} | {h['val_loss']:.4f} | {h['val_acc']:.4f} |")

    tuning_file = model_dir / "tuning.json"
    if tuning_file.exists():
        tune = json.loads(tuning_file.read_text())
        keys = sorted({k for tr in tune["trials"] for k in tr["model_kwargs"]
                       if len({str(x["model_kwargs"].get(k)) for x in tune["trials"]}) > 1})
        lines += ["", "## Hyperparameter search", "",
                  f"Grid search on a {tune['subset']:,} review training subset, "
                  f"{tune['epochs']} epochs per trial, scored on the validation set.", "",
                  "| Learning rate | " + " | ".join(keys) + " | Val accuracy |",
                  "|---|" + "---|" * len(keys) + "---|"]
        for tr in tune["trials"]:
            vals = " | ".join(str(tr["model_kwargs"][k]) for k in keys)
            lines.append(f"| {tr['lr']} | {vals} | {tr['val_accuracy']:.4f} |")

    cfg = r["config"]
    lines += ["", "## Final configuration", "", "```json", json.dumps(cfg, indent=2), "```", ""]
    (model_dir / "results.md").write_text("\n".join(lines))
    fill_readme(model_dir / "README.md", cfg)
    return name, t, r


def fill_readme(path, cfg):
    if not path.exists():
        return
    kw = cfg["model_kwargs"]
    text = path.read_text()
    for key, value in [("HIDDEN", kw.get("hidden")), ("FILTERS", kw.get("filters")),
                       ("LAYERS", kw.get("layers")), ("DROPOUT", kw.get("dropout")),
                       ("LR", cfg["lr"])]:
        if value is not None:
            text = text.replace("{" + key + "}", str(value))
    path.write_text(text)


def fill_summary(readme, rows):
    table = ["| Model | Test accuracy | F1 | ROC AUC | Train time (min) |",
             "|---|---|---|---|---|"]
    for name, t, r in rows:
        table.append(f"| [{NAMES[name]}](models/{name}) | {t['accuracy']:.4f} | {t['f1']:.4f} | "
                     f"{t['roc_auc']:.4f} | {r['train_minutes']} |")
    text = readme.read_text()
    start, end = "<!-- results -->", "<!-- /results -->"
    if start in text and end in text:
        before, rest = text.split(start, 1)
        after = rest.split(end, 1)[1]
        readme.write_text(before + start + "\n" + "\n".join(table) + "\n" + end + after)
    return "\n".join(table)


if __name__ == "__main__":
    rows = [write_results(d) for d in sys.argv[1:]]
    print(fill_summary(Path(__file__).resolve().parent.parent / "README.md", rows))
