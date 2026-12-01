"""1D convolutional trojan detector.

The netlist is read as a sequence of gates in topological order (by logic depth). Each position
carries the gate's features plus a summary of its fan-in and fan-out (see ghostgate.sequence).
A stack of residual dilated 1D convolutions (dilations 1, 2, 4, 8, repeated) gives every gate a
receptive field of about +-60 neighbouring gates. Output: one trojan logit per gate.
"""
import torch.nn as nn

from ghostgate import circuit as C
from ghostgate import sequence as S


class CNNDetector(nn.Module):
    def __init__(self, in_dim=C.NUM_FEATURES, hid=96, blocks=8, kernel=5):
        super().__init__()
        assert kernel % 2 == 1, "kernel must be odd"
        self.config = dict(in_dim=in_dim, hid=hid, blocks=blocks, kernel=kernel)
        self.inp = nn.Sequential(nn.Linear(S.SUMMARY_MULT * in_dim, hid), nn.ReLU(), nn.Linear(hid, hid))
        self.norms = nn.ModuleList(nn.LayerNorm(hid) for _ in range(blocks))
        self.convs = nn.ModuleList()
        for i in range(blocks):
            d = 2 ** (i % 4)
            self.convs.append(nn.Sequential(
                nn.Conv1d(hid, hid, kernel, padding=d * (kernel - 1) // 2, dilation=d), nn.ReLU(),
                nn.Conv1d(hid, hid, 1)))
        self.head = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))

    def receptive_field(self):
        k = self.config["kernel"]
        return 1 + sum((k - 1) * 2 ** (i % 4) for i in range(self.config["blocks"]))

    def forward(self, x, src, dst, batch=None):
        h = self.inp(S.local_summary(x, src, dst))
        seq, mask, idx, _ = S.to_sequences(h, x, batch, random_ties=self.training)
        m = mask.unsqueeze(1).to(seq.dtype)                 # [B, 1, L]
        z = seq.transpose(1, 2) * m                          # [B, H, L]
        for norm, conv in zip(self.norms, self.convs):      # pre-norm residual blocks; padding kept at 0
            y = norm(z.transpose(1, 2)).transpose(1, 2) * m
            z = z + conv(y) * m
        logits = self.head(z.transpose(1, 2)).squeeze(-1)  # [B, L]
        return S.from_sequences(logits, idx)
