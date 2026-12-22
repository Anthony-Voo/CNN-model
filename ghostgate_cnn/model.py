"""1D convolutional trojan detector.

The netlist is read as a sequence of gates in topological order (by logic depth). Each position
carries the gate's features plus a summary of its fan-in and fan-out (see ghostgate.sequence).
A stack of residual dilated 1D convolutions (dilations 1, 2, 4, 8, repeated) gives every gate a
receptive field of about +-60 neighbouring gates. Output: one trojan logit per gate.

Accuracy options (both off by default, so older checkpoints load and behave exactly as before):

  wire=N   N "wire" layers spread between the convolution blocks. A convolution only sees gates that
           happen to sit nearby in the ordering; the gates a trojan is actually wired to are usually
           far away in it. A wire layer hands every gate the mean / max / min of the current state of
           the gates feeding it and the gates it feeds, so stacked layers follow a trigger's wiring
           hop by hop. The smallest trojans (one trigger gate piggy-backing on an already-rare net,
           plus a payload) are invisible without this. Each layer's last weight starts at zero, so a
           trained plain CNN can be upgraded in place (ghostgate_cnn.finetune) without losing anything.

  regs=1   register-aware. Flip-flops are cut before the CNN sees a design, so a counter is a set of inputs and
           outputs with nothing to show that it feeds itself, and a trigger flag is an input like any other.
           Trojans built from those went straight past the plain CNN. With regs=1 every gate also gets
           7 features (is it a register, a pin, does it drive a register, how does it behave over 64 clock
           cycles from reset; see ghostgate.registers), and each wire layer also passes state between a
           register's output and its own next-state net, so loops through registers become visible. The new
           weights start at zero too. `x` then has the extra columns appended, and each register is an extra
           edge D -> Q: the only edges that end in an input. Without them it scores as if none were known.

  score(..., views=K)   test-time: score the circuit under K orderings (same-depth gates shuffled)
           and keep each gate's highest score. K times slower, fewer misses.
"""
import torch
import torch.nn as nn

from ghostgate import circuit as C
from ghostgate import sequence as S
from ghostgate.registers import NUM_EXTRA


def wire_agg(h, src, dst):
    """[mean, max, min of the fan-in rows | mean, max, min of the fan-out rows] -> [n, 6H]."""
    n, f = h.shape

    def agg(to, frm):
        cnt = torch.zeros(n, device=h.device).index_add_(0, to, torch.ones(to.numel(), device=h.device))
        has = (cnt > 0)[:, None]
        v = h[frm]
        ix = to[:, None].expand(-1, f)
        mean = torch.zeros(n, f, device=h.device).index_add_(0, to, v) / cnt.clamp(min=1)[:, None]
        mx = torch.full((n, f), -1e4, device=h.device).scatter_reduce(0, ix, v, "amax")
        mn = torch.full((n, f), 1e4, device=h.device).scatter_reduce(0, ix, v, "amin")
        zero = torch.zeros_like(mx)
        return [mean, torch.where(has, mx, zero), torch.where(has, mn, zero)]

    return torch.cat(agg(dst, src) + agg(src, dst), -1)


class CNNDetector(nn.Module):
    def __init__(self, in_dim=C.NUM_FEATURES, hid=96, blocks=8, kernel=5, wire=0, regs=0):
        super().__init__()
        assert kernel % 2 == 1, "kernel must be odd"
        self.config = dict(in_dim=in_dim, hid=hid, blocks=blocks, kernel=kernel)
        if wire:
            self.config["wire"] = wire  # only stored when on: plain checkpoints keep their old config
        self.in_dim, self.regs = in_dim, int(regs)
        if regs:
            assert wire, "regs needs wire layers"
            self.config["regs"] = 1
        self.inp = nn.Sequential(nn.Linear(S.SUMMARY_MULT * in_dim, hid), nn.ReLU(), nn.Linear(hid, hid))
        self.norms = nn.ModuleList(nn.LayerNorm(hid) for _ in range(blocks))
        self.convs = nn.ModuleList()
        for i in range(blocks):
            d = 2 ** (i % 4)
            self.convs.append(nn.Sequential(
                nn.Conv1d(hid, hid, kernel, padding=d * (kernel - 1) // 2, dilation=d), nn.ReLU(),
                nn.Conv1d(hid, hid, 1)))
        self.head = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))
        # wire layers: one before the first block, the rest evenly spread after blocks
        self.wire_at = sorted({-1} | {round((k + 1) * blocks / wire) - 1 for k in range(wire - 1)}) if wire else []
        self.wire_norms = nn.ModuleList(nn.LayerNorm(hid) for _ in self.wire_at)
        self.wires = nn.ModuleList(
            nn.Sequential(nn.Linear(7 * hid, 2 * hid), nn.ReLU(), nn.Linear(2 * hid, hid)) for _ in self.wire_at)
        for w in self.wires:  # start as a no-op
            nn.init.zeros_(w[-1].weight)
            nn.init.zeros_(w[-1].bias)

        if regs:
            self.reg_inp = nn.Sequential(nn.Linear(S.SUMMARY_MULT * NUM_EXTRA, hid), nn.ReLU(), nn.Linear(hid, hid))
            self.reg_wires = nn.ModuleList(
                nn.Sequential(nn.Linear(3 * hid, hid), nn.ReLU(), nn.Linear(hid, hid)) for _ in self.wire_at)
            for m in [self.reg_inp, *self.reg_wires]:
                nn.init.zeros_(m[-1].weight)
                nn.init.zeros_(m[-1].bias)

    def receptive_field(self):
        k = self.config["kernel"]
        return 1 + sum((k - 1) * 2 ** (i % 4) for i in range(self.config["blocks"]))

    def _wire(self, k, z, idx, src, dst, reg=None):
        """z [B, H, L] -> z + (update from each gate's wired neighbours)."""
        order, b, pos = idx
        rows = z.transpose(1, 2)[b, pos]                    # gate states, in sequence order
        h = torch.empty_like(rows)
        h[order] = rows                                      # ... back in gate-number order
        hn = self.wire_norms[k](h)
        upd = self.wires[k](torch.cat([hn, wire_agg(hn, src, dst)], -1))
        if reg is not None:
            rd, rq = reg  # state of my next-state net (if I am a register) | of the registers I drive
            a = torch.zeros_like(hn).index_copy_(0, rq, hn[rd])
            cnt = hn.new_zeros(hn.size(0)).index_add_(0, rd, hn.new_ones(rd.numel()))
            b2 = torch.zeros_like(hn).index_add_(0, rd, hn[rq]) / cnt.clamp(min=1)[:, None]
            upd = upd + self.reg_wires[k](torch.cat([hn, a, b2], -1))
        d = z.new_zeros(z.size(0), z.size(2), z.size(1))
        d[b, pos] = upd[order]
        return z + d.transpose(1, 2)

    def forward(self, x, src, dst, batch=None, random_ties=None):
        reg = None
        if self.regs:
            xr = x[:, self.in_dim:]
            x = x[:, :self.in_dim]
            loop = x[dst, C.PI] == 1  # only a register link ends in an input
            reg = (src[loop], dst[loop])
            src, dst = src[~loop], dst[~loop]
        h = self.inp(S.local_summary(x, src, dst))
        if reg is not None and xr.size(1):
            h = h + self.reg_inp(S.local_summary(xr, src, dst))
        ties = self.training if random_ties is None else random_ties
        seq, mask, idx, _ = S.to_sequences(h, x, batch, random_ties=ties)
        m = mask.unsqueeze(1).to(seq.dtype)                 # [B, 1, L]
        z = seq.transpose(1, 2) * m                          # [B, H, L]
        if -1 in self.wire_at:
            z = self._wire(0, z, idx, src, dst, reg)
        for i, (norm, conv) in enumerate(zip(self.norms, self.convs)):  # pre-norm residual blocks; padding kept at 0
            y = norm(z.transpose(1, 2)).transpose(1, 2) * m
            z = z + conv(y) * m
            if i in self.wire_at:
                z = self._wire(self.wire_at.index(i), z, idx, src, dst, reg)
        logits = self.head(z.transpose(1, 2)).squeeze(-1)  # [B, L]
        return S.from_sequences(logits, idx)

    @torch.no_grad()
    def score(self, x, src, dst, batch=None, views=4):
        """Per-gate logits, taking the highest over `views` orderings of the circuit (the first is the
        fixed test-time ordering, so views=1 equals forward())."""
        out = self.forward(x, src, dst, batch, random_ties=False)
        for _ in range(views - 1):
            out = torch.maximum(out, self.forward(x, src, dst, batch, random_ties=True))
        return out
