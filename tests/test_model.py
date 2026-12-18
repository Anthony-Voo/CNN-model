"""Checks that matter for a fair comparison: shapes, no answer leak via gate numbering, batching = alone."""
import numpy as np
import torch

from ghostgate import circuit as C
from ghostgate.selfplay import EPS, collate, graph
from ghostgate_cnn.model import CNNDetector


def trojan_graphs(n=3, seed=0):
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        c = C.random_circuit(rng, 16, int(rng.integers(60, 200)))
        r = C.random_trojan(rng, c, C.simulate(c, rng=rng), EPS)
        if r:
            out.append(graph(*r))
    return out


def relabel(g, perm):
    """Same circuit with gates renumbered: node i becomes perm[i]."""
    inv = torch.empty_like(perm); inv[perm] = torch.arange(len(perm))
    return dict(x=g["x"][inv], y=g["y"][inv], src=perm[g["src"]], dst=perm[g["dst"]], troj=g["troj"])


def run(det, gs):
    b = collate(gs)
    with torch.no_grad():
        return det(b["x"], b["src"], b["dst"], b["batch"]), b["batch"]


def test_shapes_and_gradients():
    det = CNNDetector()
    b = collate(trojan_graphs())
    out = det(b["x"], b["src"], b["dst"], b["batch"])
    assert out.shape == (b["x"].size(0),)
    out.sum().backward()
    assert all(p.grad is not None for p in det.parameters())


def test_gate_numbering_does_not_matter():
    torch.manual_seed(0)
    det = CNNDetector().eval()
    g = trojan_graphs(1)[0]
    perm = torch.randperm(g["x"].size(0))
    a, _ = run(det, [g])
    b, _ = run(det, [relabel(g, perm)])
    assert torch.allclose(a, b[perm], atol=1e-4), "output depends on gate numbering (answer leak)"


def test_batched_equals_alone():
    torch.manual_seed(0)
    det = CNNDetector().eval()
    gs = trojan_graphs(3, seed=1)
    together, batch = run(det, gs)
    for i, g in enumerate(gs):
        alone, _ = run(det, [g])
        assert torch.allclose(together[batch == i], alone, atol=1e-4), "padding/batching changes results"


def wired(seed=0):
    """A wire-layer CNN with non-zero wire weights (they start at zero = no-op)."""
    torch.manual_seed(seed)
    det = CNNDetector(wire=4)
    for w in det.wires:
        torch.nn.init.normal_(w[-1].weight, std=0.05)
    return det.eval()


def test_wire_layers_keep_the_fairness_guarantees():
    det = wired()
    g = trojan_graphs(1)[0]
    perm = torch.randperm(g["x"].size(0))
    a, _ = run(det, [g])
    b, _ = run(det, [relabel(g, perm)])
    assert torch.allclose(a, b[perm], atol=1e-4), "wire layers leak gate numbering"
    gs = trojan_graphs(3, seed=1)
    together, batch = run(det, gs)
    for i, g in enumerate(gs):
        alone, _ = run(det, [g])
        assert torch.allclose(together[batch == i], alone, atol=1e-4), "wire layers mix circuits in a batch"


def test_upgrading_a_plain_cnn_changes_nothing_until_trained():
    torch.manual_seed(0)
    plain = CNNDetector().eval()
    up = CNNDetector(wire=4).eval()
    missing = up.load_state_dict(plain.state_dict(), strict=False)
    assert not missing.unexpected_keys and all(k.startswith("wire") for k in missing.missing_keys)
    gs = trojan_graphs(2)
    assert torch.allclose(run(plain, gs)[0], run(up, gs)[0], atol=1e-5)
    assert "wire" not in plain.config  # plain checkpoints keep their old config


def test_one_view_score_equals_forward():
    det = wired()
    b = collate(trojan_graphs(2))
    one = det.score(b["x"], b["src"], b["dst"], b["batch"], views=1)
    more = det.score(b["x"], b["src"], b["dst"], b["batch"], views=3)
    assert torch.equal(one, run(det, trojan_graphs(2))[0]) and bool((more >= one).all())


if __name__ == "__main__":
    test_shapes_and_gradients(); test_gate_numbering_does_not_matter(); test_batched_equals_alone()
    test_wire_layers_keep_the_fairness_guarantees(); test_upgrading_a_plain_cnn_changes_nothing_until_trained()
    test_one_view_score_equals_forward()
    print("all cnn model tests passed")
