"""Neural intent classifier (spec 1.a, approach 2): classify_embed(text, extraction) -> IntentPrediction.

Model: sentence-transformers/all-MiniLM-L6-v2 (free, runs locally on CPU, ~90 MB downloaded on first use).

How it decides:
  1. Names and years are masked first (entities.mask: "Hamilton versus Rosberg in 2016" ->
     "driver versus driver in season"), so the vectors carry the wording of the question, not who it is about.
  2. The example phrasings in intent_examples.py are embedded once per process (normalised vectors).
  3. A message's score for an intent is its cosine similarity to that intent's examples: either the nearest example
     ("max") or the mean of the examples ("centroid"). Masked/unmasked and max/centroid are chosen by leave-one-out
     accuracy on the examples; `python -m preprocessing.intent_embed` prints all four.
  4. UNSURE when the best score is below MIN_SCORE or its margin over the runner-up is below MIN_MARGIN.
     Both thresholds are tuned by leave-one-out on the examples only (never on the labelled test set):
     each example is classified against all the others, and the thresholds maximise
     (correct accepted - wrong accepted), so a wrong answer costs more than asking the user to rephrase.
  5. Out of scope is never decided by similarity alone (spec). The shared rule (intent_rules.oos_signal) decides it;
     if the nearest intent is out_of_scope but no rule agrees, the answer is UNSURE.

names_intent comes from the same cue words as the rule classifier, so both methods treat follow-ups alike.

Run `python -m preprocessing.intent_embed` from milestone3/ to print the tuned thresholds and leave-one-out accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np

from contracts import OUT_OF_SCOPE, UNSURE, Extraction, IntentPrediction

from .entities import mask
from .intent_examples import EXAMPLES
from .intent_rules import oos_signal, scores as rule_scores

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MIN_SCORE_FLOOR = 0.30

# Replaceable for tests (a function list[str] -> array of shape (n, d)); None = the real model.
ENCODER: Callable[[list[str]], np.ndarray] | None = None


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def encode(texts: list[str]) -> np.ndarray:
    vecs = np.asarray(ENCODER(texts) if ENCODER else _model().encode(texts, batch_size=64, show_progress_bar=False),
                      dtype=np.float32)
    return vecs / np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12, None)


@dataclass
class EmbedIndex:
    labels: list[str]            # label of each example row
    texts: list[str]
    vectors: np.ndarray          # (n_examples, dim), unit length, in the chosen variant
    masked: bool                 # embed entities.mask(text) instead of the raw text
    mode: str                    # "max" (nearest example) or "centroid" (mean of the intent's examples)
    min_score: float
    min_margin: float
    loo_accuracy: float          # accuracy over accepted examples in leave-one-out, after thresholds
    loo_unsure_rate: float
    variants: dict = None        # (masked, mode) -> leave-one-out accuracy with no thresholds, for the report

    def intent_scores(self, query: np.ndarray) -> dict[str, float]:
        return _scores(self.labels, self.vectors, query, self.mode)


def _scores(labels: list[str], vectors: np.ndarray, query: np.ndarray, mode: str,
            exclude: int | None = None) -> dict[str, float]:
    """Similarity of `query` to each intent. `exclude` leaves one example row out (leave-one-out)."""
    out: dict[str, float] = {}
    for label in dict.fromkeys(labels):
        rows = [i for i, lab in enumerate(labels) if lab == label and i != exclude]
        if not rows:
            continue
        if mode == "max":
            out[label] = float(np.max(vectors[rows] @ query))
        else:
            centre = vectors[rows].mean(axis=0)
            out[label] = float(centre @ query / max(np.linalg.norm(centre), 1e-12))
    return out


def _ranked(scores: dict[str, float]) -> tuple[str, float, str | None, float]:
    items = sorted(scores.items(), key=lambda kv: -kv[1])
    best, best_s = items[0]
    second, second_s = items[1] if len(items) > 1 else (None, -1.0)
    return best, best_s, second, best_s - second_s


def _loo_rows(labels: list[str], vectors: np.ndarray, mode: str) -> list[tuple[float, float, bool]]:
    rows = []
    for i in range(len(labels)):
        best, best_s, _, margin = _ranked(_scores(labels, vectors, vectors[i], mode, exclude=i))
        rows.append((best_s, margin, best == labels[i]))
    return rows


def tune(labels: list[str], vectors: np.ndarray, mode: str = "max") -> tuple[float, float, float, float]:
    """Leave-one-out on the examples -> (min_score, min_margin, accuracy on accepted, unsure rate).
    Thresholds maximise (correct accepted - wrong accepted): asking to rephrase is cheaper than a wrong answer."""
    rows = _loo_rows(labels, vectors, mode)
    best_key, best_val = (0.0, 0.0), None
    # the spec requires a real minimum score, so the search starts at MIN_SCORE_FLOOR: below it the cut-off would
    # never fire and only the margin would decide (no labelled question scored under 0.30 with all-MiniLM-L6-v2)
    for min_score in np.arange(MIN_SCORE_FLOOR, 0.80, 0.01):
        for min_margin in np.arange(0.0, 0.10, 0.005):
            accepted = [ok for s, m, ok in rows if s >= min_score and m >= min_margin]
            value = sum(accepted) - (len(accepted) - sum(accepted))
            if best_val is None or value > best_val:      # ties keep the lowest thresholds (fewer UNSURE)
                best_key, best_val = (round(float(min_score), 3), round(float(min_margin), 3)), value
    min_score, min_margin = best_key
    accepted = [ok for s, m, ok in rows if s >= min_score and m >= min_margin]
    return (min_score, min_margin, (sum(accepted) / len(accepted)) if accepted else 0.0,
            1 - len(accepted) / len(rows))


@lru_cache(maxsize=1)
def index() -> EmbedIndex:
    labels = [label for label, texts in EXAMPLES.items() for _ in texts]
    texts = [t for ts in EXAMPLES.values() for t in ts]
    encoded = {False: encode(texts), True: encode([mask(t) for t in texts])}
    variants = {(m, mode): float(np.mean([ok for _, _, ok in _loo_rows(labels, encoded[m], mode)]))
                for m in (True, False) for mode in ("max", "centroid")}
    masked, mode = max(variants, key=lambda k: (variants[k], k[0], k[1] == "centroid"))  # ties: masked, centroid
    min_score, min_margin, acc, unsure = tune(labels, encoded[masked], mode)
    return EmbedIndex(labels, texts, encoded[masked], masked, mode, min_score, min_margin, acc, unsure, variants)


def classify_embed(text: str, extraction: Extraction) -> IntentPrediction:
    idx = index()
    query = encode([mask(text) if idx.masked else text])[0]
    best, best_s, second, margin = _ranked(idx.intent_scores(query))
    names_intent = bool(rule_scores(text, extraction))

    if oos_signal(text, extraction):
        label = OUT_OF_SCOPE                                  # the rule decides out of scope, never similarity alone
        names_intent = True
    elif best == OUT_OF_SCOPE:
        label = UNSURE                                        # nearest is out of scope but no rule agrees
    elif best_s < idx.min_score or margin < idx.min_margin:
        label = UNSURE
    else:
        label = best
    return IntentPrediction(label=label, score=round(best_s, 4), second=second, margin=round(margin, 4),
                            names_intent=names_intent, method="embedding")


if __name__ == "__main__":
    idx = index()
    print(f"model {MODEL_NAME}: {len(idx.texts)} examples, {len(set(idx.labels))} intents")
    print("leave-one-out accuracy, no thresholds:")
    for (m, mode), acc in sorted(idx.variants.items(), key=lambda kv: -kv[1]):
        print(f"  {'masked' if m else 'raw   '} {mode:8} {acc:.3f}")
    print(f"chosen: {'masked' if idx.masked else 'raw'} text, {idx.mode}")
    print(f"tuned by leave-one-out: MIN_SCORE={idx.min_score}  MIN_MARGIN={idx.min_margin}")
    print(f"leave-one-out accuracy on accepted examples {idx.loo_accuracy:.3f}, UNSURE rate {idx.loo_unsure_rate:.3f}")
