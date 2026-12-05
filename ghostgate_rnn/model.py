"""Bidirectional recurrent trojan detector (LSTM by default, GRU optional).

The netlist is read like a sentence: gates in topological order (by logic depth), each carrying
its features plus a summary of its fan-in and fan-out (see ghostgate.sequence). A bidirectional
multi-layer LSTM reads the whole circuit forwards (inputs -> outputs) and backwards, so every
gate's prediction can draw on everything upstream and downstream of it, not only nearby gates.
Output: one trojan logit per gate.
"""
import torch
import torch.nn as nn

from ghostgate import circuit as C
from ghostgate import sequence as S


class RNNDetector(nn.Module):
    def __init__(self, in_dim=C.NUM_FEATURES, hid=64, layers=2, cell="lstm"):
        super().__init__()
        assert cell in ("lstm", "gru")
        self.config = dict(in_dim=in_dim, hid=hid, layers=layers, cell=cell)
        self.inp = nn.Sequential(nn.Linear(S.SUMMARY_MULT * in_dim, hid), nn.ReLU(), nn.Linear(hid, hid))
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(hid, hid, num_layers=layers, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.LayerNorm(2 * hid), nn.Linear(2 * hid, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, x, src, dst, batch=None):
        h = self.inp(S.local_summary(x, src, dst))
        seq, mask, idx, counts = S.to_sequences(h, x, batch, random_ties=self.training)
        out = self.birnn(seq, counts)
        logits = self.head(out).squeeze(-1)  # [B, L]
        return S.from_sequences(logits, idx)

    def birnn(self, seq, counts):
        """Bidirectional multi-layer pass of self.rnn over a padded batch [B, L, D] (real lengths `counts`).

        Same weights and same results as running self.rnn on a packed sequence (outputs and gradients
        match to float rounding), but ~5x faster on CPU, where PyTorch's packed-sequence path is slow.
        Each direction runs on plain padded input: the forward direction meets padding only after a
        circuit's real gates; the backward direction runs on each circuit's real gates reversed in
        place (padding stays at the end), so it never reads padding either."""
        r = self.rnn
        B, L, _ = seq.shape
        t = torch.arange(L, device=seq.device)[None].expand(B, L)
        c = counts.to(seq.device)[:, None]
        ridx = torch.where(t < c, c - 1 - t, t)
        flip = lambda y: y.gather(1, ridx[..., None].expand(-1, -1, y.size(-1)))
        x = seq
        for layer in range(r.num_layers):
            x = torch.cat([self._direction(x, layer, ""), flip(self._direction(flip(x), layer, "_reverse"))], -1)
        return x

    def _direction(self, x, layer, sfx):
        r = self.rnn
        w = [getattr(r, f"{n}_l{layer}{sfx}") for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
        h0 = x.new_zeros(1, x.size(0), r.hidden_size)
        if isinstance(r, nn.LSTM):
            return torch.lstm(x, (h0, h0), w, True, 1, 0.0, self.training, False, True)[0]
        return torch.gru(x, h0, w, True, 1, 0.0, self.training, False, True)[0]
