"""Intent classifier comparison (spec 1.a / 6): both methods on evaluation/intent_labelled.csv.

Run from milestone3/:
    python -m evaluation.eval_intent                      # both methods
    python -m evaluation.eval_intent --methods rules      # only the rule classifier (no model download)
    python -m evaluation.eval_intent --data holdout       # the 100-question holdout set -> results/holdout/

Writes into evaluation/results/:
    intent_metrics.json                 accuracy, accuracy on answered questions, UNSURE rate, per-class recall, latency
    intent_predictions_<method>.csv     every question with the predicted label, score, runner-up and margin
    intent_confusion_<method>.png       confusion matrix (rows = true label, columns = predicted, incl. UNSURE)

Scoring: UNSURE counts as wrong for accuracy (the user has to rephrase), and is also reported on its own.
Deploy rule: the method with the higher accuracy among those with an UNSURE rate of at most MAX_UNSURE.
Only rules and embedding (the two approaches the spec compares) can be deployed. "hybrid" (rules first, embedding
when the rules are unsure) is evaluated and reported as an experiment, never recommended.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from contracts import INTENTS, UNSURE  # noqa: E402
from preprocessing import DEFAULT_METHOD, DEPLOYABLE, classify, extract  # noqa: E402

LABELLED = ROOT / "evaluation" / "intent_labelled.csv"
HOLDOUT = ROOT / "evaluation" / "intent_holdout.csv"
RESULTS = ROOT / "evaluation" / "results"
MAX_UNSURE = 0.15
METHODS = ["rules", "embedding", "hybrid"]


def load_labelled(path: Path = LABELLED) -> pd.DataFrame:
    df = pd.read_csv(path)
    bad = sorted(set(df.label) - set(INTENTS))
    if bad:
        raise ValueError(f"unknown labels in {path.name}: {bad}")
    counts = df.label.value_counts()
    thin = {label: int(counts.get(label, 0)) for label in INTENTS if counts.get(label, 0) < 5}
    if len(df) < 60 or thin:
        print(f"warning: {len(df)} rows; intents with fewer than 5 rows: {thin}")
    return df


def evaluate(df: pd.DataFrame, method: str) -> tuple[pd.DataFrame, dict]:
    rows = []
    for text, label in zip(df.text, df.label):
        ex = extract(text)
        start = time.perf_counter()
        pred = classify(text, method, ex)
        rows.append({"text": text, "label": label, "predicted": pred.label, "score": pred.score,
                     "second": pred.second, "margin": pred.margin, "names_intent": pred.names_intent,
                     "correct": pred.label == label, "unsure": pred.label == UNSURE,
                     "ms": round(1000 * (time.perf_counter() - start), 2)})
    p = pd.DataFrame(rows)
    answered = p[~p.unsure]
    metrics = {
        "n": len(p),
        "accuracy": round(float(p.correct.mean()), 4),
        "answered_accuracy": round(float(answered.correct.mean()), 4) if len(answered) else 0.0,
        "unsure_rate": round(float(p.unsure.mean()), 4),
        "per_class_recall": {label: round(float(p[p.label == label].correct.mean()), 4)
                             for label in INTENTS if (p.label == label).any()},
        "mean_ms": round(float(p.ms[1:].mean() if len(p) > 1 else p.ms.mean()), 2),   # first call loads the model
    }
    return p, metrics


def plot_confusion(p: pd.DataFrame, method: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = INTENTS + [UNSURE]
    cm = pd.crosstab(p.label, p.predicted).reindex(index=INTENTS, columns=cols, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(INTENTS)), INTENTS, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=8,
                        color="white" if v > cm.values.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true label")
    acc = p.correct.mean()
    ax.set_title(f"Intent confusion matrix: {method} (accuracy {acc:.0%}, n={len(p)})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def recommend(all_metrics: dict) -> str | None:
    all_metrics = {m: v for m, v in all_metrics.items() if m in DEPLOYABLE}
    ok = {m: v for m, v in all_metrics.items() if v["unsure_rate"] <= MAX_UNSURE}
    pool = ok or all_metrics
    return max(pool, key=lambda m: (pool[m]["accuracy"], -pool[m]["unsure_rate"])) if pool else None


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--data", choices=["labelled", "holdout"], default="labelled",
                    help="holdout: evaluation/intent_holdout.csv, a second set written after the first comparison")
    args = ap.parse_args(argv)

    out = RESULTS if args.data == "labelled" else RESULTS / "holdout"
    df = load_labelled(LABELLED if args.data == "labelled" else HOLDOUT)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "intent_metrics.json"
    all_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    all_metrics = {m: v for m, v in all_metrics.items() if m in METHODS}

    for method in args.methods:
        p, metrics = evaluate(df, method)
        all_metrics[method] = metrics
        p.to_csv(out / f"intent_predictions_{method}.csv", index=False)
        plot_confusion(p, method, out / f"intent_confusion_{method}.png")
        wrong = p[~p.correct]
        print(f"\n== {method}: accuracy {metrics['accuracy']:.1%}, on answered {metrics['answered_accuracy']:.1%}, "
              f"UNSURE {metrics['unsure_rate']:.1%}, {metrics['mean_ms']} ms per question")
        for _, r in wrong.iterrows():
            print(f"   wrong: {r.label:24} -> {r.predicted:24} {r.text}")

    best = recommend(all_metrics)
    all_metrics["_deploy"] = best
    metrics_path.write_text(json.dumps(all_metrics, indent=2))

    methods = [m for m in METHODS if m in all_metrics]
    print("\nper-class recall")
    print(f"  {'intent':26}" + "".join(f"{m:>12}" for m in methods))
    for label in INTENTS:
        print(f"  {label:26}" + "".join(f"{all_metrics[m]['per_class_recall'].get(label, 0):>12.0%}" for m in methods))
    print(f"  {'ACCURACY':26}" + "".join(f"{all_metrics[m]['accuracy']:>12.1%}" for m in methods))
    print(f"  {'UNSURE rate':26}" + "".join(f"{all_metrics[m]['unsure_rate']:>12.1%}" for m in methods))
    if all(m in all_metrics for m in DEPLOYABLE):
        print(f"\ndeploy: {best}  (higher accuracy with UNSURE <= {MAX_UNSURE:.0%}; hybrid is not deployable)")
        if best != DEFAULT_METHOD:
            print(f"  DEFAULT_METHOD in preprocessing/__init__.py is {DEFAULT_METHOD!r}: change it to {best!r}")
    if "style" in df:                                        # holdout: plain wording vs roundabout phrasing
        print("\naccuracy by question style")
        for style, g in df.groupby("style"):
            accs = []
            for m in methods:
                pm = pd.read_csv(out / f"intent_predictions_{m}.csv").loc[g.index]
                accs.append(f"{pm.correct.mean():>12.1%}")
            print(f"  {style:26}" + "".join(accs))
    print(f"results written to {out}")
    return all_metrics


if __name__ == "__main__":
    main()
