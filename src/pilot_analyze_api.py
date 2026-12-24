"""Pilot with hosted models: the measures of pilot_analyze.py, for each generator against the human passages on the same topics."""
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pilot_analyze import ROOT, surface, with_ci

SHOW = ["auc_standard", "auc_folded", "caught_standard", "caught_folded", "d_caught", "caught_folded_own_threshold", "fpr_folded"]


def main():
    result = {}
    for path in sorted((ROOT / "results/pilot_api").glob("*.jsonl")):
        cell = {}
        for r in map(json.loads, open(path, encoding="utf8")):
            cell[r["generator"], r["topic"], r["spelling"]] = r["score"]
        result[path.stem] = {}
        for g in sorted({k[0] for k in cell} - {"human"}):
            topics = sorted({k[1] for k in cell if k[0] == g})
            m = np.array([[cell[a, t, s] for a in ("human", g) for s in ("standard", "folded")] for t in topics])
            result[path.stem][g] = dict(n=len(m), **with_ci(m))
    human = {r["id"]: r for r in map(json.loads, open(ROOT / "data/pilot/human.jsonl", encoding="utf8"))}
    texts = {}
    for r in map(json.loads, open(ROOT / "data/pilot/machine_api.jsonl", encoding="utf8")):
        if r["machine"]:
            texts.setdefault(r["model"], {})[r["id"]] = r["machine"]
    result["surface_features_auc"] = {}
    for g, made in texts.items():
        x = surface([human[t]["human"] for t in made] + list(made.values()))
        y, host = np.repeat([0, 1], len(made)), [human[t]["host"] for t in made] * 2
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        p = cross_val_predict(model, x, y, groups=host, cv=GroupKFold(10), method="predict_proba")[:, 1]
        result["surface_features_auc"][g] = round(roc_auc_score(y, p), 3)
    (ROOT / "results/pilot_api_summary.json").write_text(json.dumps(result, indent=1))
    for name, r in result.items():
        print("\n##", name)
        for g, v in r.items():
            print(f"  {g:38}", v if not isinstance(v, dict) else f"n={v['n']} " + "; ".join(f"{k} {v[k]}" for k in SHOW))


if __name__ == "__main__":
    sys.exit(main())
