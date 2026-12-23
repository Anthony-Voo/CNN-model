"""Set a checkpoint's decision cutoff from a calibration set, by an explicit policy.

    python -m ghostgate_cnn.calibrate runs/recall/best.pt --calib data/calib_real.pt --out runs/recall/strict.pt \
                                      --catch 1.0 --margin 2.0
    python -m ghostgate_cnn.calibrate runs/recall/best.pt --calib data/calib_real.pt --out runs/recall/balanced.pt \
                                      --miss-cost 4

Three policies:
  --false-alarm F        the cutoff that flags the share F of the calibration set's clean circuits.
  --catch F --margin M   recall first: the highest cutoff that still catches the share F of the calibration
                         trojans (1.0 = all of them), then lowered by M logits as a safety margin for
                         designs the calibration set does not cover. This is the "let nothing through" mode.
  --miss-cost C          cheapest trade when a missed trojan costs C false alarms (the default policy of
                         ghostgate_cnn.finetune).
Calibrate on circuits like the ones the detector will be used on. The cutoff that is right for random
synthetic circuits is far too high for real hardware and the other way round (see README).
Self-play (ghostgate_cnn.train) re-tunes its own cutoff at every exam; this tool is for the checkpoint you
hand to ghostgate.detect / ghostgate.compare / a scanner.
"""
import argparse
import json

import numpy as np
import torch

from ghostgate.compare import load_detector

from .exam import score
from .finetune import pick_cutoff


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--calib", required=True, help="set(s) from ghostgate_cnn.hardset, comma-separated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--catch", type=float, default=None, help="share of calibration trojans to catch (1.0 = all)")
    ap.add_argument("--false-alarm", type=float, default=None, help="share of clean calibration circuits to flag")
    ap.add_argument("--margin", type=float, default=0.0, help="extra logits below that cutoff")
    ap.add_argument("--miss-cost", type=float, default=4.0)
    ap.add_argument("--only", default=None, choices=["real", "synth"], help="use only these calibration circuits")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    gs = []
    for f in a.calib.split(","):
        gs += torch.load(f, weights_only=False)
    if a.only:
        gs = [g for g in gs if (g["source"] == "synth") == (a.only == "synth")]  # real: windows and whole designs
    det, _ = load_detector(a.checkpoint)
    top = np.array([v.max() for v in score(det, gs)])
    lab = np.array([g["troj"] for g in gs]) == 1
    if a.false_alarm is not None:
        neg = np.sort(top[~lab])[::-1]
        thr = float(neg[min(len(neg) - 1, int(a.false_alarm * len(neg)))])
        policy = dict(policy="false_alarm", target=a.false_alarm)
    elif a.catch is not None:
        pos = np.sort(top[lab])
        thr = float(pos[min(len(pos) - 1, int(round((1 - a.catch) * len(pos))))] - 1e-4 - a.margin)
        policy = dict(policy="catch", catch=a.catch, margin=a.margin)
    else:
        thr = pick_cutoff(top, lab, a.miss_cost)[0]
        policy = dict(policy="cost", miss_cost=a.miss_cost)
    res = dict(policy, cutoff=round(thr, 4), calib=a.calib, circuits=len(gs),
               missed=int((top[lab] <= thr).sum()), trojaned=int(lab.sum()),
               false_alarm=round(float((top[~lab] > thr).mean()), 4))
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    ck["threshold"] = thr
    ck["state"] = dict(ck["state"], thr=thr)
    ck["calibration"] = res
    torch.save(ck, a.out)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
