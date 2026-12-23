# GhostGate CNN: convolutional hardware-trojan detector

This is the **CNN** contender in a three-way comparison: GNN vs. CNN vs. RNN, all finding hardware trojans in gate-level netlists. The circuits, trojans, self-play attacker, exams, curriculum and auto-backup all come from the shared [`ghostgate`](https://github.com/Anthony-Voo/self-testing-model) package. Only the detector differs, so the comparison is fair.

## How the CNN sees a chip
* The netlist is read as a **sequence of gates in topological order**: inputs first, outputs last, sorted by logic depth.
* Each position carries the gate's features plus a summary of what feeds it and what it feeds.
* **8 residual dilated 1D convolution blocks** (dilations 1, 2, 4, 8, ×2, kernel 5) let each gate look at about ±60 neighbouring gates in that order.
* Output: one trojan score per gate.

**Fair-comparison guarantees** are checked in `tests/test_model.py`:
* Renumbering the gates doesn't change any prediction. Inserted trojan gates have the highest numbers, so numbering must not leak the answer.
* Batching gives identical results to running each circuit alone.

## Run
```bash
git clone https://github.com/Anthony-Voo/CNN-model && cd CNN-model
```
```bash
pip install -r requirements.txt
```
```bash
python -m ghostgate_cnn.train --run-dir runs/default --git-sync
```
* `--git-sync` backs up to this repo's `checkpoints` branch every 30 min and resumes from it.
* Model size options: `--cnn-hid`, `--cnn-blocks`, `--cnn-kernel`, `--cnn-wire`.
* Shared options: `--threads`, `--eval-every`, and so on. See `python -m ghostgate_cnn.train --help`.
* Tests: `python tests/test_model.py`.

## Accuracy first: recall-first training (`runs/recall2`)

Self-play alone left the CNN with a blind spot. On circuits cut from real designs it had never seen
(`data/test_real.pt`: 1807 trojaned, 1193 clean, trojans from every source in the GhostGate repos) it
missed 37 trojans and raised an alarm on 14.5% of the clean circuits; nearly all misses were 2-3 gate
trojans made by the *other* runs' attackers (the RNN run's above all). Catching every one of them needed
a cutoff that flags 53% of clean circuits.

| checkpoint | cutoff | trojans missed | false alarms | gates/s |
|---|---|---|---|---|
| `runs/default/best.pt` (self-play, it 449,400) | its own | 37 / 1807 | 14.5% | 379k |
| `runs/recall2/balanced.pt` | a miss costs 4 false alarms | 10 / 1807 | 0.9% | 115k |
| `runs/recall2/strict.pt` | catch all calibration trojans, minus 2 logits | **0 / 1807** | 19.0% | 115k |

Both cutoffs were chosen on other circuits (`data/calib_real.pt`, windows of the training designs), never on
the test set. `strict.pt` is the "nothing gets through" setting: use it when something downstream (a
proof, a second model, a person) checks each alarm. It is 3.3x slower than the plain CNN; that was traded
for accuracy on purpose.

What changed:

1. **`ghostgate_cnn.hardset`** builds labelled circuits ahead of time on all cores, from every trojan
   source at once, weighted towards the attackers the CNN was missing. Self-play builds circuits one by one
   inside the training loop, which is why it runs at ~0.1 iterations/s on a CPU.
2. **`ghostgate_cnn.finetune`** trains on those sets with a loss in which a missed trojan costs 4 false
   alarms, every insertion must outscore the innocent gates of its circuit, and the circuits the model
   still gets wrong or nearly wrong are replayed twice per epoch. Two rounds: 16,000 circuits, then 32,000.
3. **Wire layers** (`--cnn-wire`, `CNNDetector(wire=4)`): four layers between the convolutions that give
   each gate the state of the gates it is wired to. They start as exact no-ops, so the self-play
   checkpoint is upgraded in place. With them the model is no longer a pure sequence model: the "same
   information as the GNN/RNN" comparison at the top of this README holds only for `wire=0`. In a like-for-like
   run they lowered false alarms at 99% catch from 26% to 20%; most of the gain comes from points 1-2.
4. **More real designs** (`designs_extra/`: ISCAS-85/89), 19 more to cut training windows from, and three
   more that are never trained on (`designs_holdout/`).
5. **`ghostgate_cnn.calibrate`** sets the cutoff by an explicit policy, on circuits like the ones the
   detector will be used on. A cutoff tuned on random synthetic circuits is wrong for real hardware.
6. **`ghostgate_cnn.exam`** reports misses per trojan source and what catching all of them costs.

```bash
python -m ghostgate_cnn.hardset  --out data/train.pt      --n 16000 --seed 1000000
python -m ghostgate_cnn.hardset  --out data/calib.pt      --n 2000  --seed 5000000 --levels 4,5,6,7,8,9
python -m ghostgate_cnn.hardset  --out data/calib_real.pt --n 2000  --seed 6000000 --levels 4,5,6,7,8,9 --real-frac 1
python -m ghostgate_cnn.hardset  --out data/test_real.pt  --n 3000  --seed 9500000 --levels 4,5,6,7,8,9 --real-frac 1 --split holdout
python -m ghostgate_cnn.finetune --from runs/default/best.pt --data data/train.pt --calib data/calib.pt --out runs/recall --wire 4
python -m ghostgate_cnn.calibrate runs/recall/latest.pt --calib data/calib_real.pt --out runs/recall/strict.pt --catch 1.0 --margin 2
python -m ghostgate_cnn.exam runs/default/best.pt runs/recall/strict.pt --data data/test_real.pt
python -m ghostgate_cnn.train --run-dir runs/recall --cnn-wire 4      # more self-play from the fine-tuned model
```

Limits, measured:

* **Random synthetic circuits stay hard.** There the fine-tuned CNN (balanced cutoff) still misses 36 of 1246 trojans at a 5.5%
  false-alarm rate (the self-play checkpoint: 210 of 1246 at 0.8%), and catching all of them would flag almost every
  clean circuit: a 2-gate trojan in random logic looks like the random logic around it.
* The trojans in the test set come from the same attackers the training set used (other circuits, other
  seeds, real designs never trained on). A new kind of attacker has not been tested.
* Zero misses is a result on this test set, not a guarantee.
* Scoring a circuit under several gate orderings (`CNNDetector.score(views=K)`) was tried and did not help.

## Register and input-pin trojans (`--seq-frac`)

Every trojan above is a few combinational gates on rare nets. Trojans written in SystemVerilog mostly use
counters, state machines, sticky flags or an extra input pin instead, and scramble, block or leak whole
words. `ghostgate.seqtrojan` (in self-testing-model) builds those, plus ordinary counters, state machines,
capture registers and resets that are labelled clean.

```bash
python -m ghostgate_cnn.hardset --out data/train_reg.pt --n 16000 --seed 1000000 --seq-frac 0.5
python -m ghostgate_cnn.hardset --out data/calib_reg.pt --n 2000  --seed 5000000 --seq-frac 0.5 --real-frac 0.7
python -m ghostgate_cnn.hardset --out data/test_reg.pt  --n 2000  --seed 9500000 --seq-frac 1 --real-frac 1 --split holdout
python -m ghostgate_cnn.finetune --from runs/recall3/best.pt --data data/train_reg.pt --calib data/calib_reg.pt --out runs/reg
python -m ghostgate_cnn.exam runs/recall3/best.pt runs/reg/best.pt --data data/test_reg.pt
```

**Register-aware CNN (`--regs`).** The plain CNN cannot see that a counter feeds itself, or that a flag never
moves after reset, because flip-flops are cut before it looks. With `regs=1` it gets both (see `model.py` and
`ghostgate.registers`). An existing checkpoint is upgraded in place and scores exactly as before until trained:
add `--regs` to all three `hardset` commands and to `finetune`. Continue self-play with
`ghostgate_cnn.train --run-dir runs/reg --cnn-wire 4 --cnn-regs 1 --seq-n 6`. In self-play its batches skip the
trojan maker's circuits, which carry no register view; `hardset` includes them.

**Synthesize trojan and host together (`--resynth-frac`, `--hidden-frac`).** Trojans added to a finished netlist
look bolted on, and the CNN learned that look: on 80 test trojans the register-aware CNN caught 76 as built and 22
after the same circuits went through synthesis as one design. Real trojans always go through it. `--resynth-frac 0.8`
does that to 80% of the circuits, clean ones included. `--hidden-frac 0.1` makes 10% of the register trojans use
only registers the design already has. Both need `--regs`; the first needs `yosys` on the PATH (OSS CAD Suite).

```bash
python -m ghostgate_cnn.hardset --regs --out data/train_joint.pt --n 16000 --seed 1100000 --seq-frac 0.55 --real-frac 0.6 --hidden-frac 0.1 --resynth-frac 0.8
python -m ghostgate_cnn.hardset --regs --out data/calib_joint.pt --n 2000 --seed 5000000 --seq-frac 0.5 --real-frac 0.7 --hidden-frac 0.1 --resynth-frac 1
python -m ghostgate_cnn.finetune --from runs/joint/start.pt --regs --data data/train_joint.pt --calib data/calib_joint.pt --out runs/joint
```

Held-out synthesized set, 420 trojaned and 280 clean, after 5,100 training circuits:

| Model | AUC | Caught, cutoff at 10% false alarms on calibration | False alarms there |
|---|---|---|---|
| Register-aware, bolted-on training | 0.796 | 155 | 25 |
| Same, plus joint synthesis | 0.925 | 334 | 31 |

This has not carried over to GHOST. At those cutoffs the two catch 2 and 1 of 13, each with one false alarm on
9 clean designs. The cutoff `finetune` picks by default is recall-first and flags 42% of clean test circuits, so
pick one with `ghostgate_cnn.calibrate` before scanning real designs.

**Whole real designs (`--whole-frac`, `--split calib`).** The CNN trained only on windows, and flagged whole clean
designs far more often than windows of the same designs. `--whole-frac 0.5` makes half of the real-design circuits
an entire design of up to `--whole-max` gates, clean and trojaned alike. The real designs come from 33 GitHub
repositories, and training (`designs_extra/`), calibration (`designs_calib/`) and testing (`designs_holdout/`) never
share one. Sources and licenses: the README in each folder and `DESIGN_LICENSES.md`.

```bash
python -m ghostgate_cnn.hardset --regs --out data/train_whole.pt --n 16000 --seed 2100000 --seq-frac 0.55 --real-frac 0.85 --whole-frac 0.5 --hidden-frac 0.1 --resynth-frac 0.8 --clean-frac 0.5
python -m ghostgate_cnn.hardset --regs --out data/calib_whole.pt --n 1500 --seed 6000000 --split calib --seq-frac 0.6 --real-frac 1 --whole-frac 0.5 --hidden-frac 0.1 --resynth-frac 1 --clean-frac 0.5
python -m ghostgate_cnn.hardset --regs --out data/test_whole.pt --n 1500 --seed 9700000 --split holdout --seq-frac 0.7 --real-frac 1 --whole-frac 1 --hidden-frac 0.1 --resynth-frac 1 --clean-frac 0.5
python -m ghostgate_cnn.finetune --from runs/whole/start.pt --regs --data data/train_whole.pt --calib data/calib_whole.pt --out runs/whole
python -m ghostgate_cnn.calibrate runs/whole/best.pt --calib data/calib_whole.pt --false-alarm 0.1 --out runs/whole/final.pt
```

After 4,500 training circuits, every cutoff set at 10% false alarms on the calibration designs:

| Model | AUC, held-out designs | Trojans caught there | False alarms there | Untouched whole designs flagged | GHOST caught | GHOST/EPFL clean flagged |
|---|---|---|---|---|---|---|
| Register-aware, bolted-on training | 0.681 | 83/294 | 30/306 | 7/45 | 2/13 | 1/9 |
| Plus joint synthesis | 0.819 | 185/294 | 53/306 | 8/45 | 1/13 | 1/9 |
| Plus whole designs | 0.893 | 227/294 | 45/306 | 4/45 | 1/13 | 0/9 |

* `--seq-frac 0` (the default) builds exactly the sets it built before.
* In self-play, `ghostgate_cnn.train --seq-n 6` adds 6 of them, and 6 clean circuits, to every detector batch.
* They follow the GhostGate rules: no new ports and at most 250 added gates (0.5% of a 50,000-cell netlist).
  Trojans that need a new pin, as in several GHOST designs, are left out (`seqtrojan.insert(ports=True)`).
* Keep GHOST and other public benchmarks for testing. Never add them to these sets.

## Compare against the GNN and RNN
From any folder where all three packages are installed:
```bash
python -m ghostgate.compare --level 4 gnn=PATH/self-testing-model/runs/default/best.pt cnn=runs/default/best.pt rnn=PATH/RNN-model/runs/default/best.pt
```
Results are broken down by area:
* false alarms on clean chips,
* random, stealthy and camouflaged trojans,
* trojans from each run's own trained attacker (`--attackers ...`),
* speed.
