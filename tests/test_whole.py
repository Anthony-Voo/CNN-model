import os
import re

import numpy as np

from ghostgate import realdesigns as RD
from ghostgate import selfplay as SP
from ghostgate_cnn import hardset as H


def test_repositories_never_cross_splits():
    """Training, calibration and held-out designs come from different GitHub repositories."""
    def repos(folder):
        return set(re.findall(r"https://github.com/\S+", open(os.path.join(folder, "README.md")).read()))
    a, b, c = (repos(f) for f in (H.EXTRA, H.CALIB, H.HELD))
    table = lambda s: {x for x in s if "santoshsmalagi" not in x and "lsils" not in x}
    a, b, c = table(a), table(b), table(c)
    assert a and b and c and not (a & b or a & c or b & c)


def test_whole_designs_are_used_clean_and_trojaned():
    lib = RD.Library({k: v for k, v in RD.load_folder(H.CALIB).items() if v.n < 700})
    sizes = {d.n for d in lib.designs}
    assert H.whole(np.random.default_rng(0), lib, 700).n in sizes
    assert H.whole(np.random.default_rng(0), lib, 5) is None
    SP.VIEW["regs"] = True
    try:
        c = H.make(1, 4, "clean", lib, 1.0, None, 0, whole_frac=1.0)
        t = H.make(2, 4, "seq:counter", lib, 1.0, None, 1, whole_frac=1.0)
    finally:
        SP.VIEW["regs"] = False
    assert c["source"] == t["source"] == "whole" and not c["troj"] and t["troj"]
    assert c["x"].shape[0] in sizes             # the entire design, not a window of it
