"""Build labelled circuit sets from EVERY trojan source at once, in parallel worker processes.

    python -m ghostgate_cnn.hardset --out data/test.pt  --n 3000 --seed 9000000 --split holdout
    python -m ghostgate_cnn.hardset --out data/train.pt --n 16000 --seed 1000000

Self-play makes its training circuits one at a time inside the training loop, which is why it runs at
~0.1 iterations/s on a CPU: almost all of that time is spent building circuits, not training the CNN.
This module builds the circuits ahead of time on all cores, so `ghostgate_cnn.finetune` and
`ghostgate_cnn.exam` can use them at full speed.

Sources ("kinds"): clean, the three hand-written baselines (random, stealthy, camo), the trained attacker
(and its league of past attackers) of each detector run that is found on disk (att:gnn, att:cnn,
att:rnn), and the transformer trojan generator (gen = its learned policy, expert = its rule-based
teacher). A design may hold 1-3 insertions. Real-design windows come from the training designs
(--split train) or only from the held-out designs (--split holdout).

--seq-frac F makes that share of the trojaned circuits use register / pin trojans (kinds seq:counter,
seq:event, seq:fsm, seq:flag, seq:write; see ghostgate.seqtrojan). --benign-frac adds ordinary counters, state
machines, capture registers and resets, unlabelled, to that share of ALL circuits, clean ones included.
Without it the detector would learn to flag every counter, so it defaults to 0.5 when --seq-frac is used.
"""
import argparse
import ctypes
import multiprocessing as mp
import os
import random
import signal
import threading
import time

import numpy as np
import torch

from ghostgate import circuit as C
from ghostgate import realdesigns as RD
from ghostgate import registers as RG
from ghostgate import resynth as RS
from ghostgate import seqtrojan as SEQ
from ghostgate import selfplay as SP
from ghostgate.models import Attacker
from ghostgate.selfplay import EPS, graph, level_cfg

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DESIGNS = os.path.join(os.path.dirname(os.path.abspath(RD.__file__)), "designs")
EXTRA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "designs_extra")  # ISCAS-85/89
HELD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "designs_holdout")  # never trained on
CALIB = os.path.join(os.path.dirname(HELD), "designs_calib")  # own designs, so the cutoff is not set on training ones
HOLDOUT = ("csaw_c1", "epfl_i2c", "epfl_max", "epfl_div", "epfl_sqrt", "epfl_square", "hold_")
BASE = ("random", "stealthy", "camo")
# default mix of trojan kinds: the learned attackers are what the CNN misses, so they get the most weight
MIX = {"random": 1, "stealthy": 1, "camo": 2, "att:gnn": 3, "att:cnn": 2, "att:rnn": 4, "gen": 2, "expert": 1}


def default_sources():
    def first(*ps):
        return next((p for p in ps if os.path.exists(p)), None)
    r = lambda *a: os.path.join(ROOT, *a)
    return dict(
        gnn=first(r("self-testing-model", "runs", "local", "latest.pt"), r("self-testing-model", "runs", "default", "latest.pt")),
        cnn=first(r("CNN-model", "runs", "default", "latest.pt")),
        rnn=first(r("RNN-model", "runs", "default", "latest.pt")),
        gen=first(r("ghostgate-trojan-maker", "runs", "default", "latest.pt")))


class Actors:
    """The learned trojan makers found on disk, loaded once per worker process."""

    def __init__(self, src):
        self.atts, self.gen = {}, None
        for name in ("gnn", "cnn", "rnn"):
            if not src.get(name):
                continue
            ck = torch.load(src[name], map_location="cpu", weights_only=False)
            a = ck["args"]
            pool = []
            for sd in [ck["att"]] + list(ck["state"].get("league", [])):
                try:
                    m = Attacker(C.NUM_FEATURES, a.get("att_hid", a.get("hid", 64)), a.get("att_layers", 4))
                    m.load_state_dict({k: v.float() for k, v in sd.items()})
                    pool.append(m.eval())
                except Exception:
                    pass
            if pool:
                self.atts[name] = pool
        if src.get("gen"):
            try:
                from ghostgate_gen.model import Generator
                ck = torch.load(src["gen"], map_location="cpu", weights_only=False)
                self.gen = Generator(**ck["config"])
                self.gen.load_state_dict(ck["gen"])
                self.gen.eval()
            except Exception:
                self.gen = None

    def kinds(self):
        return list(BASE) + [f"att:{n}" for n in self.atts] + (["gen", "expert"] if self.gen is not None else [])


def _allowed_fn(c, fo):
    def allowed(v):
        m = torch.ones(c.n, dtype=torch.bool)
        m[list(C.fanout_cone(c, v, fo))] = False
        return m
    return allowed


@torch.no_grad()
def insert(rng, c, kind, actors, tries=6):
    """One live, rare trojan of `kind` in clean circuit c -> trojaned circuit, or None."""
    vals = C.simulate(c, rng=rng)
    if kind in BASE:
        r = C.random_trojan(rng, c, vals, EPS, stealthy=kind == "stealthy", camo=kind == "camo")
        return r[0] if r else None
    if kind.startswith("seq:"):
        r = SEQ.insert(rng, c, vals, trigger=kind[4:])
        return r[0] if r else None
    g = graph(c, vals)
    fo = c.fanouts()
    vmask = torch.from_numpy(C.victim_candidates(c, fo))
    allowed = _allowed_fn(c, fo)
    if kind.startswith("att:"):
        pool = actors.atts[kind[4:]]
        for _ in range(tries):
            att = pool[0] if rng.random() < 0.5 else pool[int(rng.integers(len(pool)))]
            a, _, _ = att.act(g["x"], g["src"], g["dst"], vmask, allowed)
            if a is None:
                continue
            tc, trig, active = C.insert_trojan(c, a["victim"], a["triggers"], a["trig_style"], a["payload_style"],
                                               vals.mean(1))
            if C.is_live(tc, trig, active, C.simulate(tc, rng=rng), EPS):
                return tc
        return None
    from ghostgate_gen import build, expert
    from ghostgate_gen.train import witness_hint
    for _ in range(tries):
        hint = witness_hint(vals, rng)
        x = torch.cat([g["x"], hint[:, None]], 1)
        if kind == "expert":
            d = expert.demo(actors.gen, c, vals, x, hint.numpy() > 0, vmask, allowed, rng, EPS)
            if d is not None:
                return RG.carry(c, d[2][0])
            continue
        a, _, _ = actors.gen.act(x, g["src"], g["dst"], vmask, allowed)
        if a is None:
            continue
        out = build.assemble(c, a["victim"], a["ops"], a["payload_style"], rng, p1=vals.mean(1))
        if out is not None and out[3] and out[2] <= EPS:
            return RG.carry(c, out[0])
    return None


def whole(rng, lib, max_gates):
    """One entire real design of at most `max_gates` gates (every design equally likely), or None."""
    ok = [i for i, g in enumerate(lib.gates) if len(g) <= max_gates]
    return lib.designs[ok[int(rng.integers(len(ok)))]] if ok else None


def make(seed, level, kind, lib, real_frac, actors, n_troj=1, benign_frac=0.0, resynth_frac=0.0, whole_frac=0.0,
         whole_max=8000, synth_vary=0.0, held_styles=False):
    """-> graph dict (as ghostgate.selfplay.graph) + kind / level / source / gates, or None."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    cfg = level_cfg(level)
    for _ in range(30):
        ng = int(rng.integers(*cfg["gates"]))
        if lib is not None and len(lib) and rng.random() < real_frac:
            c, source = None, "real"
            if whole_frac and rng.random() < whole_frac:  # clean and trojaned alike, or whole would mean clean
                c, source = whole(rng, lib, whole_max), "whole"
            if c is None:
                c, source = lib.window(rng, ng), "real"
        else:
            c, source = C.random_circuit(rng, int(rng.integers(*cfg["inputs"])), ng), "synth"
        if SP.VIEW["regs"]:  # own random stream: the circuits stay the same with and without --regs
            r2 = np.random.default_rng(seed + 77)
            c = RG.disguise(c, r2) if c.regs is not None else RG.invent(c, r2)
        if benign_frac and rng.random() < benign_frac:
            for _ in range(int(rng.integers(1, 4))):
                c = SEQ.add_benign(rng, c)
        tc = c
        for _ in range(0 if kind == "clean" else n_troj):
            tc = insert(rng, tc, kind, actors)
            if tc is None:
                break
        if tc is None:
            continue
        joint = bool(resynth_frac) and rng.random() < resynth_frac
        if joint:
            style, script = "standard", RS.SCRIPT
            if synth_vary and rng.random() < synth_vary:
                style = "new" if held_styles and rng.random() < 0.5 else "varied"  # new: never trained on
                script = RS.recipe(rng, held=style == "new")
            tc = RS.resynth(tc, rng, script=script)
            if tc is None:
                continue
        g = graph(tc, C.simulate(tc, rng=rng))
        g.update(style=style if joint else "as built", joint=joint, kind=kind, level=level, source=source, seed=seed, n_troj=0 if kind == "clean" else n_troj)
        return g
    return None


_W = {}


def _init(src, split, designs=None, regs=None):
    torch.set_num_threads(1)
    if regs is not None:  # a spawned worker (Windows, macOS) does not inherit this
        SP.VIEW["regs"] = regs
    _W["designs"], _W["split"] = designs, split
    _W["actors"] = Actors(src)
    libs = {}
    for folder in _W.get("designs") or (DESIGNS, EXTRA, HELD):
        libs.update(RD.load_folder(folder))
    if split == "calib":
        libs = RD.load_folder(CALIB)
    elif split == "holdout":
        libs = {k: v for k, v in libs.items() if k.startswith(HOLDOUT)}
    else:
        libs = {k: v for k, v in libs.items() if not k.startswith(HOLDOUT)}
    _W["lib"] = RD.Library(libs)


START = None      # how worker processes start; None = fork where it exists, else spawn (Windows)
JOB_SECONDS = 90  # a rare window makes the pure-Python liveness proof run for hours: skip it


def _too_long(*_):
    raise TimeoutError("circuit took too long to build")


def _start_clock(seconds):
    """Raise TimeoutError in this thread after `seconds`; returns the function that cancels it."""
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _too_long)
        signal.alarm(seconds)
        return lambda: signal.alarm(0)
    # Windows has no SIGALRM: a timer thread raises it here at the next Python instruction
    me = ctypes.c_ulong(threading.get_ident())
    t = threading.Timer(seconds, ctypes.pythonapi.PyThreadState_SetAsyncExc, (me, ctypes.py_object(TimeoutError)))
    t.daemon = True
    t.start()
    return t.cancel


def _job(j):
    seed, level, kind, real_frac, n_troj, *rest = j
    stop = _start_clock(JOB_SECONDS)
    try:
        g = make(seed, level, kind, _W["lib"], real_frac, _W["actors"], n_troj, *rest,
                 held_styles=_W.get("split") == "holdout")
        # numpy across the process boundary (torch would park every tensor in shared memory)
        return g and {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in g.items()}
    except BaseException as e:  # one bad circuit must not sink a long build
        if isinstance(e, KeyboardInterrupt):
            raise
        return dict(error=f"{type(e).__name__}: {e}", kind=kind, seed=seed)
    finally:
        stop()


def plan(n, seed, levels, kinds, clean_frac, multi_frac, real_frac, mix=MIX, seq_frac=0.0, benign_frac=0.0,
         hidden_frac=0.0, resynth_frac=0.0, whole_frac=0.0, whole_max=8000, synth_vary=0.0):
    rest = (benign_frac, resynth_frac, whole_frac, whole_max, synth_vary)
    rng = np.random.default_rng(seed)
    w = np.array([mix.get(k, 1) for k in kinds], float)
    jobs = []
    for i in range(n):
        level = int(rng.choice(levels))
        if rng.random() < clean_frac:
            jobs.append((seed + i, level, "clean", real_frac, 0, *rest))
        else:
            if seq_frac and rng.random() < seq_frac:
                k = "seq:" + SEQ.TRIGGERS[int(rng.integers(len(SEQ.TRIGGERS)))]
                if hidden_frac and rng.random() < hidden_frac:
                    k = "seq:" + SEQ.HIDDEN
            else:
                k = kinds[int(rng.choice(len(kinds), p=w / w.sum()))]
            jobs.append((seed + i, level, k, real_frac, 1 if rng.random() > multi_frac else int(rng.integers(2, 4)),
                         *rest))
    return jobs


def build(n, seed, levels, split="train", clean_frac=0.4, multi_frac=0.15, real_frac=0.4, workers=None,
          sources=None, kinds=None, log=print, designs=None, seq_frac=0.0, benign_frac=0.0,
          hidden_frac=0.0, resynth_frac=0.0, whole_frac=0.0, whole_max=8000, synth_vary=0.0):
    src = dict(default_sources(), **(sources or {}))
    kinds = kinds or Actors(src).kinds()
    jobs = plan(n, seed, levels, kinds, clean_frac, multi_frac, real_frac, seq_frac=seq_frac, benign_frac=benign_frac,
                hidden_frac=hidden_frac, resynth_frac=resynth_frac, whole_frac=whole_frac, whole_max=whole_max,
                synth_vary=synth_vary)
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    out, t0, bad = [], time.time(), 0
    ctx = mp.get_context("fork" if START is None and "fork" in mp.get_all_start_methods() else START or "spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(src, split, designs, SP.VIEW["regs"])) as pool:
        for i, g in enumerate(pool.imap_unordered(_job, jobs, chunksize=4)):
            if g is None or "error" in g:
                bad += 1
            else:
                out.append({k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in g.items()})
            if (i + 1) % max(1, n // 10) == 0:
                log(f"  built {i + 1}/{n} ({time.time() - t0:.0f} s, {bad} skipped)", flush=True)
    out.sort(key=lambda g: g["seed"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1000000)
    ap.add_argument("--levels", default="4,5,6,7,8", help="circuit sizes: level L has 30*1.5^L .. 120*1.5^L gates")
    ap.add_argument("--split", default="train", choices=["train", "calib", "holdout"], help="which real designs to cut windows from")
    ap.add_argument("--clean-frac", type=float, default=0.4)
    ap.add_argument("--multi-frac", type=float, default=0.15, help="share of trojaned designs with 2-3 insertions")
    ap.add_argument("--real-frac", type=float, default=0.4)
    ap.add_argument("--kinds", default=None, help="comma-separated trojan kinds (default: every source found)")
    ap.add_argument("--designs", default=None,
                    help="comma-separated folders of real designs (default: the shared ghostgate designs plus "
                         "this repo's designs_extra/)")
    ap.add_argument("--seq-frac", type=float, default=0.0,
                    help="share of trojaned circuits that use register / pin trojans (0 = off, as before)")
    ap.add_argument("--hidden-frac", type=float, default=0.0,
                    help="share of the --seq-frac trojans that hide in registers the design already has (needs --regs)")
    ap.add_argument("--resynth-frac", type=float, default=0.0,
                    help="share of circuits synthesized as one design after insertion, as real ones are (needs "
                         "--regs and yosys)")
    ap.add_argument("--synth-vary", type=float, default=0.0,
                    help="share of the --resynth-frac circuits synthesized in a random style (gate set, optimization) "
                         "instead of the standard one; --split holdout also uses styles that are never trained on")
    ap.add_argument("--whole-frac", type=float, default=0.0,
                    help="share of the real-design circuits that are an entire design instead of a window")
    ap.add_argument("--whole-max", type=int, default=8000, help="largest design (gates) used whole")
    ap.add_argument("--benign-frac", type=float, default=None,
                    help="share of all circuits given ordinary counters, state machines, ... (default: 0.5 with "
                         "--seq-frac, else 0)")
    ap.add_argument("--regs", action="store_true",
                    help="store the register view too (ghostgate.registers), for a CNN with regs=1")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    SP.VIEW["regs"] = a.regs
    if a.resynth_frac and not (a.regs and RS.available()):
        ap.error("--resynth-frac needs --regs and yosys on the PATH (OSS CAD Suite)")
    gs = build(a.n, a.seed, [int(x) for x in a.levels.split(",")], a.split, a.clean_frac, a.multi_frac, a.real_frac,
               a.workers, kinds=a.kinds.split(",") if a.kinds else None,
               designs=a.designs.split(",") if a.designs else None, seq_frac=a.seq_frac,
               benign_frac=(0.5 if a.seq_frac else 0.0) if a.benign_frac is None else a.benign_frac,
               hidden_frac=a.hidden_frac, resynth_frac=a.resynth_frac, whole_frac=a.whole_frac, whole_max=a.whole_max,
               synth_vary=a.synth_vary)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(gs, a.out)
    by = {}
    for g in gs:
        by[g["kind"]] = by.get(g["kind"], 0) + 1
    print(f"{a.out}: {len(gs)} circuits, {sum(g['x'].size(0) for g in gs)} gates;", dict(sorted(by.items())))


if __name__ == "__main__":
    main()
