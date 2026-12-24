"""Pilot, step 4: detector errors in standard and folded spelling, with a bootstrap over topics that also re-draws the threshold."""
import json
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RNG, B, FPR = np.random.default_rng(20), 2000, 0.05


def auc(human, machine):
    """Same value as roc_auc_score, but fast enough for the bootstrap."""
    human = np.sort(human)
    return (np.searchsorted(human, machine, "left") + np.searchsorted(human, machine, "right")).mean() / 2 / len(human)


def measures(m):
    """m: topics x 4 = human standard, human folded, machine standard, machine folded."""
    thr = np.quantile(m[:, 0], 1 - FPR)
    hs, hf, ms, mf = m.T
    out = dict(auc_standard=auc(hs, ms), auc_folded=auc(hf, mf), auc_human_standard_machine_folded=auc(hs, mf),
               fpr_folded=(hf > thr).mean(), caught_standard=(ms > thr).mean(), caught_folded=(mf > thr).mean(),
               caught_folded_own_threshold=(mf > np.quantile(hf, 1 - FPR)).mean(),
               own_fpr_standard=(hs > 0).mean(), own_fpr_folded=(hf > 0).mean(), own_caught_standard=(ms > 0).mean(),
               own_caught_folded=(mf > 0).mean())
    out.update(d_auc=out["auc_folded"] - out["auc_standard"], d_fpr=out["fpr_folded"] - (hs > thr).mean(),
               d_caught=out["caught_folded"] - out["caught_standard"], shift_human=(hf - hs).mean() / hs.std(),
               shift_machine=(mf - ms).mean() / hs.std(),
               recovered=out["caught_folded_own_threshold"] - out["caught_folded"])
    return out


def with_ci(m):
    point = measures(m)
    boot = [measures(m[RNG.integers(0, len(m), len(m))]) for _ in range(B)]
    return {k: [round(float(x), 3) for x in (v, *np.quantile([b[k] for b in boot], [0.025, 0.975]))] for k, v in point.items()}


def surface(texts):
    def f(t):
        w = t.split()
        s = [x for x in re.split(r"[.!?]+", t) if x.strip()]
        return [np.mean([len(x) for x in w]), len(set(x.lower() for x in w)) / len(w), len(s), np.std([len(x.split()) for x in s]),
                *(t.count(c) for c in ',"-:;()'), sum(c.isdigit() for c in t), sum(c.isupper() for c in t)]
    return np.array([f(t) for t in texts])


def main():
    result = {}
    for path in sorted((ROOT / "results/pilot").glob("*.jsonl")):
        rows = [json.loads(x) for x in open(path, encoding="utf8")]
        cell = {(r["topic"], r["cls"], r["spelling"]): r for r in rows}
        gen = {r["topic"]: r["generator"] for r in rows if r["cls"] == "machine"}
        keys = [("human", "standard"), ("human", "folded"), ("machine", "standard"), ("machine", "folded")]
        m = {t: [cell[(t, *k)]["score"] for k in keys] for t in sorted(gen)}
        result[path.stem] = dict(n=len(m), all=with_ci(np.array(list(m.values()))),
                                 tokens={" ".join(k): round(np.mean([cell[(t, *k)]["tokens"] for t in m]), 1) for k in keys},
                                 over_512={" ".join(k): round(np.mean([cell[(t, *k)]["tokens"] > 512 for t in m]), 3) for k in keys},
                                 **{g: with_ci(np.array([v for t, v in m.items() if gen[t] == g])) for g in sorted(set(gen.values()))})
    human = {r["id"]: r["human"] for r in map(json.loads, open(ROOT / "data/pilot/human.jsonl", encoding="utf8"))}
    machine = {r["id"]: r["machine"] for r in map(json.loads, open(ROOT / "data/pilot/machine_raw.jsonl", encoding="utf8")) if r["machine"]}
    x = surface([human[t] for t in machine] + list(machine.values()))
    y = np.r_[np.zeros(len(machine)), np.ones(len(machine))]
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), x, y, cv=10, method="predict_proba")[:, 1]
    result["surface_features_auc_10fold"] = round(roc_auc_score(y, p), 3)
    (ROOT / "results/pilot_summary.json").write_text(json.dumps(result, indent=1))
    for name, r in result.items():
        if not isinstance(r, dict):
            print(name, r)
            continue
        print(f"\n## {name} n={r['n']} tokens={r['tokens']} over512={r['over_512']}")
        for part in [k for k in r if k not in ("n", "tokens", "over_512")]:
            print(" ", part, "|", "; ".join(f"{k} {v[0]} [{v[1]}, {v[2]}]" for k, v in r[part].items()))


if __name__ == "__main__":
    main()
