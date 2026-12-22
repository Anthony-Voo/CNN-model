"""Recall-first fine-tuning of a trained CNN on a pre-built set of hard circuits.

    python -m ghostgate_cnn.hardset  --out data/train.pt --n 16000
    python -m ghostgate_cnn.hardset  --out data/calib.pt --n 2000 --seed 5000000
    python -m ghostgate_cnn.finetune --from runs/default/best.pt --data data/train.pt --calib data/calib.pt \
                                     --out runs/recall --wire 4

Why this exists next to self-play (ghostgate_cnn.train):
  * Speed. Self-play builds every circuit inside the training loop (attacker rollouts, simulation,
    liveness proofs) on one core: ~0.1 iterations/s on a CPU. Here the circuits are built once on all
    cores, and an epoch over 16,000 of them takes minutes.
  * Aim. Self-play's batch is mostly the CNN's own attacker, which it already catches. The misses come
    from OTHER attackers (the RNN run's above all), so the hard set weights those heavily.
  * Recall first. A missed trojan costs `--miss-cost` times a false alarm, in the loss and in the choice
    of the decision cutoff.
  * `--wire N` upgrades a plain CNN in place with N wire layers (see model.py); they start as no-ops, so
    nothing learned so far is lost.

The result is a normal checkpoint (best.pt / latest.pt in --out): `ghostgate.compare`, `ghostgate.detect`,
the trojan generator and `ghostgate_cnn.train --run-dir <out> --cnn-wire N` (more self-play) all load it.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ghostgate.compare import load_detector
from ghostgate.selfplay import atomic_save, auc, collate, detector_spec, graph_max

from .exam import score
from .model import CNNDetector


def batches(gs, node_budget, rng):
    """Shuffled batches of roughly `node_budget` gates, similar sizes together (less padding)."""
    idx = rng.permutation(len(gs))
    chunks = [idx[i:i + 256] for i in range(0, len(idx), 256)]
    out = []
    for ch in chunks:
        ch = sorted(ch, key=lambda i: gs[i]["x"].size(0))
        cur, n = [], 0
        for i in ch:
            k = gs[i]["x"].size(0)
            if cur and n + k > node_budget:
                out.append(cur)
                cur, n = [], 0
            cur.append(i)
            n += k
        if cur:
            out.append(cur)
    order = rng.permutation(len(out))
    return [out[i] for i in order]


def pick_cutoff(top, lab, miss_cost):
    """Cutoff minimising miss_cost * miss rate + false-alarm rate. -> (cutoff, miss, false alarm)."""
    pos, neg = np.sort(top[lab]), np.sort(top[~lab])
    u = np.unique(top)
    cands = np.concatenate([[u[0] - 1.0], (u[:-1] + u[1:]) / 2])
    miss = np.searchsorted(pos, cands, side="right") / len(pos)
    fa = 1 - np.searchsorted(neg, cands, side="right") / len(neg)
    cost = miss_cost * miss + fa
    best = np.flatnonzero(cost <= cost.min() + 1e-12)
    # among equally good cutoffs take the lowest: ties go to catching more
    i = best[0]
    return float(cands[i]), float(miss[i]), float(fa[i])


def measure(det, gs, miss_cost, views=1):
    z = score(det, gs, views)
    det.train()
    top = np.array([v.max() for v in z])
    lab = np.array([g["troj"] for g in gs]) == 1
    thr, miss, fa = pick_cutoff(top, lab, miss_cost)
    pos, neg = np.sort(top[lab]), top[~lab]
    fa99 = float((neg > pos[int(0.01 * len(pos))] - 1e-6).mean())
    return dict(cutoff=round(thr, 3), miss=round(miss, 4), false_alarm=round(fa, 4),
                cost=round(miss_cost * miss + fa, 4), auc=round(auc(top, lab.astype(int)), 5),
                false_alarm_at_99_caught=round(fa99, 4))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True, help="checkpoint to start from")
    ap.add_argument("--data", required=True, help="training set(s) from ghostgate_cnn.hardset, comma-separated")
    ap.add_argument("--calib", required=True, help="separate set for choosing the cutoff and the best epoch")
    ap.add_argument("--out", default="runs/recall")
    ap.add_argument("--wire", type=int, default=None, help="wire layers (default: keep the checkpoint's)")
    ap.add_argument("--regs", action="store_true",
                    help="upgrade to a register-aware CNN (see model.py); the sets must be built with hardset --regs")
    ap.add_argument("--epochs", type=float, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-new", type=float, default=1e-3, help="learning rate of layers the checkpoint did not have")
    ap.add_argument("--miss-cost", type=float, default=4.0, help="a missed trojan costs this many false alarms")
    ap.add_argument("--hard-boost", type=float, default=2,
                    help="before each epoch, find the circuits the model gets wrong or nearly wrong and train on "
                         "them this many extra times (0 = off)")
    ap.add_argument("--hard-margin", type=float, default=3.0, help="'nearly wrong' = within this many logits of the cutoff")
    ap.add_argument("--node-budget", type=int, default=30000, help="gates per batch")
    ap.add_argument("--eval-every", type=int, default=400, help="batches between checks on the calibration set")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "finetune.jsonl"), "a", buffering=1)

    def log(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        logf.write(json.dumps(kw) + "\n")
        print(json.dumps(kw), flush=True)

    old, ck = load_detector(a.src)
    cfg = dict(old.config)
    if a.wire is not None:
        cfg["wire"] = a.wire
    if a.regs:
        cfg["regs"] = 1
    det = CNNDetector(**cfg)
    missing = det.load_state_dict(old.state_dict(), strict=False).missing_keys
    new = [p for n, p in det.named_parameters() if n in set(missing)]
    kept = [p for n, p in det.named_parameters() if n not in set(missing)]
    opt = torch.optim.AdamW([dict(params=kept, lr=a.lr), dict(params=new, lr=a.lr_new)], weight_decay=1e-4)
    gs = []
    for f in a.data.split(","):
        gs += torch.load(f, weights_only=False)
    cal = torch.load(a.calib, weights_only=False)
    n_epochs = max(1, math.ceil(a.epochs))
    for g in opt.param_groups:
        g["base"] = g["lr"]
    log(event="start", src=a.src, src_it=ck["state"]["it"], config=cfg, new_params=sum(p.numel() for p in new),
        params=sum(p.numel() for p in det.parameters()), train=len(gs), calib=len(cal), epochs=a.epochs,
        miss_cost=a.miss_cost, hard_boost=a.hard_boost)
    m0 = measure(det, cal, a.miss_cost)
    log(event="eval", step=0, **m0)
    best = dict(m0, step=0)

    def hard_examples(thr):
        """Circuits the current model gets wrong or nearly wrong: a trojan whose most suspicious trojan
        gate is not clearly over the cutoff, a clean circuit with a gate close to it."""
        z = score(det, gs)
        det.train()
        out = []
        for i, (v, g) in enumerate(zip(z, gs)):
            if g["troj"]:
                if v[g["y"].numpy() == 1].max() < thr + a.hard_margin:
                    out.append(i)
            elif v.max() > thr - a.hard_margin:
                out.append(i)
        return out

    def save(path, m):
        st = dict(ck["state"], thr=m["cutoff"])
        out = dict(ck, det=det.state_dict(), det_spec=detector_spec(det), threshold=m["cutoff"], state=st,
                   args=dict(ck.get("args", {}), cnn_wire=cfg.get("wire", 0), cnn_regs=cfg.get("regs", 0)),
                   opt_d=torch.optim.Adam(det.parameters(), lr=ck.get("args", {}).get("lr_det", 1e-3)).state_dict(),
                   finetune=dict(vars(a), calib=m))
        atomic_save(out, path)

    save(os.path.join(a.out, "best.pt"), m0)
    last = m0
    det.train()
    step, t0, run, done = 0, time.time(), [], False
    for ep in range(n_epochs):
        plan = batches(gs, a.node_budget, rng)
        if a.hard_boost > 0:
            hard = hard_examples(best["cutoff"] if ep == 0 else last["cutoff"])
            sub = [gs[i] for i in hard]
            extra = []
            for _ in range(int(a.hard_boost)):
                extra += [[hard[j] for j in ids] for ids in batches(sub, a.node_budget, rng)]
            plan = plan + extra
            plan = [plan[i] for i in rng.permutation(len(plan))]
            log(event="hard_examples", epoch=ep, hard=len(hard), of=len(gs),
                trojaned=sum(1 for i in hard if gs[i]["troj"]), batches=len(plan))
            t0 = time.time()
        if a.epochs - ep < 1:  # fractional last epoch
            plan = plan[: int((a.epochs - ep) * len(plan))]
        for k, ids in enumerate(plan):
            step += 1
            frac = min(1.0, (ep + (k + 1) / len(plan)) / a.epochs)
            warm = min(1.0, step / 100)
            for g in opt.param_groups:
                g["lr"] = g["base"] * warm * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            done = ep == n_epochs - 1 and k == len(plan) - 1
            b = collate([gs[i] for i in ids], regs=det.regs)
            logit = det(b["x"], b["src"], b["dst"], b["batch"])
            pos = b["y"].sum().clamp(min=1)
            pw = ((b["y"].numel() - pos) / pos).clamp(max=50.0)
            loss_n = F.binary_cross_entropy_with_logits(logit, b["y"], pos_weight=pw)
            # circuit level: the most suspicious gate decides. A miss costs miss_cost false alarms.
            loss_g = F.binary_cross_entropy_with_logits(graph_max(logit, b["batch"], b["B"]), b["troj"],
                                                        pos_weight=torch.tensor(a.miss_cost))
            # every insertion must be found, not just the easiest one in the circuit: the most suspicious
            # TROJAN gate should outscore the most suspicious innocent gate of its circuit
            y = b["y"] == 1
            zt = graph_max(torch.where(y, logit, torch.full_like(logit, -1e9)), b["batch"], b["B"])
            zc = graph_max(torch.where(~y, logit, torch.full_like(logit, -1e9)), b["batch"], b["B"])
            tro = b["troj"] == 1
            loss_r = F.softplus(zc[tro] - zt[tro]).mean() if tro.any() else logit.sum() * 0
            loss = loss_n + loss_g + 0.5 * loss_r
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(det.parameters(), 1.0)
            opt.step()
            run.append(float(loss))
            if step % 50 == 0:
                log(event="train", step=step, epoch=ep, loss=round(float(np.mean(run[-50:])), 4),
                    batches_per_s=round(50 / (time.time() - t0), 2))
                t0 = time.time()
            if step % a.eval_every == 0 or done:
                m = last = measure(det, cal, a.miss_cost)
                better = (m["cost"], -m["auc"]) < (best["cost"], -best["auc"])
                log(event="eval", step=step, **m, best=better)
                save(os.path.join(a.out, "latest.pt"), m)
                if better:
                    best = dict(m, step=step)
                    save(os.path.join(a.out, "best.pt"), m)
                t0 = time.time()
    log(event="done", best=best)


if __name__ == "__main__":
    main()
