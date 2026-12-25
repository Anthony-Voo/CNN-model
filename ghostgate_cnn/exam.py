"""Recall-first exam: which trojans get past the detector, and what does catching ALL of them cost?

    python -m ghostgate_cnn.exam runs/default/best.pt data/test.pt [--views 4] [--name NAME=CKPT ...]

For every checkpoint it reports, on a set built by `ghostgate_cnn.hardset`:
  * misses per trojan source at the checkpoint's own calibrated cutoff (the number to drive to zero),
  * false alarms on clean circuits at that cutoff,
  * the price of zero misses: the false-alarm rate when the cutoff is lowered until every trojan in
    the set is caught (and at 99% / 99.5% caught), which does not depend on how the cutoff was chosen,
  * speed in gates per second.
`--views N` scores each circuit under N random orderings of same-depth gates and keeps each gate's
highest score (slower, catches more; see CNNDetector.score).
"""
import argparse
import json
import time

import numpy as np
import torch

from ghostgate.compare import load_detector
from ghostgate.selfplay import auc, collate


@torch.no_grad()
def score(det, gs, views=1, max_nodes=60000):
    """Per-circuit (highest gate logit, highest trojan-gate logit, per-gate logits) for each graph."""
    det.eval()
    z = [None] * len(gs)
    order = sorted(range(len(gs)), key=lambda i: gs[i]["x"].size(0))
    i = 0
    while i < len(order):
        j, n = i, 0
        while j < len(order) and (j == i or n + gs[order[j]]["x"].size(0) <= max_nodes):
            n += gs[order[j]]["x"].size(0)
            j += 1
        b = collate([gs[k] for k in order[i:j]], regs=getattr(det, "regs", 0))
        if views > 1 and hasattr(det, "score"):
            lg = det.score(b["x"], b["src"], b["dst"], b["batch"], views=views)
        else:
            lg = det(b["x"], b["src"], b["dst"], b["batch"])
        for t, k in enumerate(order[i:j]):
            z[k] = lg[b["batch"] == t].numpy()
        i = j
    return z


def report(z, gs, thr):
    top = np.array([v.max() for v in z])
    lab = np.array([g["troj"] for g in gs]) == 1
    kinds = np.array([g["kind"] for g in gs])
    pos, neg = top[lab], top[~lab]
    out = dict(cutoff=round(float(thr), 3), trojaned=int(lab.sum()), clean=int((~lab).sum()),
               missed=int((pos <= thr).sum()), miss_rate=round(float((pos <= thr).mean()), 4),
               false_alarm=round(float((neg > thr).mean()), 4), auc=round(auc(top, lab.astype(int)), 5))
    src = np.array([g.get("source", "?") for g in gs])
    out["by_source"] = {k: dict(missed=f"{int((top[lab & (src == k)] <= thr).sum())}/{int((lab & (src == k)).sum())}",
                                false_alarm=round(float((top[~lab & (src == k)] > thr).mean()), 4))
                        for k in sorted(set(src)) if (lab & (src == k)).any() and (~lab & (src == k)).any()}
    sty = np.array([g.get("style", "") for g in gs])
    if len(set(sty)) > 1:                     # synthesis styles (hardset --synth-vary); "new" was never trained on
        out["by_style"] = {k: dict(missed=f"{int((top[lab & (sty == k)] <= thr).sum())}/{int((lab & (sty == k)).sum())}",
                                   false_alarm=f"{int((top[~lab & (sty == k)] > thr).sum())}/{int((~lab & (sty == k)).sum())}")
                           for k in sorted(set(sty))}
    out["missed_by_kind"] = {k: f"{int((top[(kinds == k)] <= thr).sum())}/{int((kinds == k).sum())}"
                             for k in sorted(set(kinds[lab]))}
    # trojan gates: how many of them are flagged in the designs that were caught (localization)
    tp = fp = fn = 0
    for v, g in zip(z, gs):
        if g["troj"]:
            y = g["y"].numpy() == 1
            f = v > thr
            tp += int((f & y).sum()); fp += int((f & ~y).sum()); fn += int((~f & y).sum())
    out["gate_precision"], out["gate_recall"] = round(tp / max(tp + fp, 1), 4), round(tp / max(tp + fn, 1), 4)
    srt = np.sort(pos)
    price = {}
    for name, q in (("100%", 0), ("99.5%", int(0.005 * len(srt))), ("99%", int(0.01 * len(srt)))):
        c = srt[q] - 1e-6
        price[name] = dict(cutoff=round(float(c), 3), false_alarm=round(float((neg > c).mean()), 4))
    out["false_alarm_when_catching"] = price
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="+", help="checkpoint path, or NAME=path")
    ap.add_argument("--data", required=True)
    ap.add_argument("--views", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    gs = []
    for f in a.data.split(","):
        gs += torch.load(f, weights_only=False)
    res = {}
    for spec in a.checkpoint:
        name, path = spec.split("=", 1) if "=" in spec else (spec, spec)
        det, ck = load_detector(path)
        t0 = time.time()
        z = score(det, gs, a.views)
        secs = time.time() - t0
        r = report(z, gs, float(getattr(det, "threshold", 0.0)))
        r["gates_per_second"] = int(sum(len(v) for v in z) / secs)
        r["it"], r["views"] = ck["state"]["it"], a.views
        res[name] = r
        print(name, json.dumps(r, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
