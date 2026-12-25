"""Register-aware CNN: a no-op until trained, sees loops through registers, keeps the fairness rules."""
import numpy as np
import torch

from ghostgate import circuit as C
from ghostgate import registers as RG
from ghostgate import selfplay as SP
from ghostgate import seqtrojan as S
from ghostgate_cnn.model import CNNDetector


def graphs(n, seed=0):
    out, was = [], SP.VIEW["regs"]
    SP.VIEW["regs"] = True
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        c = RG.invent(C.random_circuit(rng, 30, 150 + 40 * i), rng)
        c = S.insert(rng, c)[0]
        out.append(SP.graph(c, C.simulate(c, rng=rng)))
    SP.VIEW["regs"] = was
    return out


def run(det, gs, regs):
    b = SP.collate(gs, regs=regs)
    with torch.no_grad():
        return det(b["x"], b["src"], b["dst"], b["batch"]), b["batch"]


def trained(seed=0):
    torch.manual_seed(seed)
    det = CNNDetector(wire=4, regs=1).eval()
    for m in [det.reg_inp, *det.reg_wires, *det.wires]:  # leave the no-op start
        torch.nn.init.normal_(m[-1].weight, std=0.05)
    return det


def test_upgrade_is_exact():
    torch.manual_seed(1)
    old = CNNDetector(wire=4).eval()
    for w in old.wires:
        torch.nn.init.normal_(w[-1].weight, std=0.05)
    new = CNNDetector(wire=4, regs=1).eval()
    miss = new.load_state_dict(old.state_dict(), strict=False)
    assert not miss.unexpected_keys and all(k.startswith("reg_") for k in miss.missing_keys)
    gs = graphs(3)
    assert torch.allclose(run(old, gs, 0)[0], run(new, gs, 1)[0], atol=1e-5)


def test_batched_equals_alone():
    det, gs = trained(), graphs(4)
    z, batch = run(det, gs, 1)
    for i, g in enumerate(gs):
        assert torch.allclose(z[batch == i], run(det, [g], 1)[0], atol=1e-4)


def test_register_links_matter_and_numbering_does_not():
    det, g = trained(), graphs(1)[0]
    z = run(det, [g], 1)[0]
    cut = dict(g, rs=g["rs"][:0], rd=g["rd"][:0])
    assert not torch.allclose(z, run(det, [cut], 1)[0], atol=1e-3)
    n = g["x"].size(0)
    p = torch.randperm(n)
    inv = torch.empty_like(p); inv[p] = torch.arange(n)
    h = dict(g, x=g["x"][p], xr=g["xr"][p], y=g["y"][p], **{k: inv[g[k]] for k in ("src", "dst", "rs", "rd")})
    assert torch.allclose(z[p], run(det, [h], 1)[0], atol=1e-3)


def test_gradients_reach_the_new_layers():
    det = CNNDetector(wire=4, regs=1)
    b = SP.collate(graphs(2), regs=1)
    det(b["x"], b["src"], b["dst"], b["batch"]).sum().backward()
    assert all(m[-1].weight.grad.abs().sum() > 0 for m in [det.reg_inp, *det.reg_wires])


if __name__ == "__main__":
    for f in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        f(); print("ok", f.__name__)


def test_slow_circuits_are_skipped_without_sigalrm():
    """Windows has no SIGALRM; a circuit that takes too long must still be skipped, not hang the build."""
    import time
    from ghostgate_cnn import hardset as H

    def slow(*_, **__):
        t = time.time()
        while time.time() - t < 20:
            pass

    old = H.make, H.JOB_SECONDS, H.signal, dict(H._W)
    H.make, H.JOB_SECONDS, H.signal = slow, 1, object()
    H._W.update(lib=None, actors=None)
    try:
        for _ in range(3):
            assert "TimeoutError" in H._job((1, 4, "clean", 0, 0, 0, 0))["error"]
        H.make = lambda *_, **__: None
        assert H._job((1, 4, "clean", 0, 0, 0, 0)) is None
        time.sleep(1.5)                       # a cancelled clock never fires
    finally:
        H.make, H.JOB_SECONDS, H.signal = old[:3]
        H._W.clear()
        H._W.update(old[3])
