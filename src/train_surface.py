"""Baseline: logistic regression on surface features (word length, punctuation, digits, capitals), trained like train_detector.py."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from items import items
from pilot_analyze import surface
from train_detector import OUT, training_texts


def main():
    todo = list(items())
    features = surface([t for _, t in todo])
    for spelling in ("standard", "both"):
        rows = training_texts(spelling)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(surface([t for t, _ in rows]), [y for _, y in rows])
        with open(OUT / f"trained_surface_{spelling}_0.jsonl", "w", encoding="utf8") as f:
            for (r, _), s in zip(todo, model.decision_function(features)):
                f.write(json.dumps(dict(r, score=float(s), tokens=0)) + "\n")
        print("surface", spelling, len(rows), "training texts,", len(np.unique(features, axis=0)), "distinct rows")


if __name__ == "__main__":
    main()
