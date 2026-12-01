"""Bidirectional recurrent trojan detector (LSTM by default, GRU optional).

The netlist is read like a sentence: gates in topological order (by logic depth), each carrying
its features plus a summary of its fan-in and fan-out (see ghostgate.sequence). A bidirectional
multi-layer LSTM reads the whole circuit forwards (inputs -> outputs) and backwards, so every
gate's prediction can draw on everything upstream and downstream of it, not only nearby gates.
Output: one trojan logit per gate.
"""
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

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
        packed = pack_padded_sequence(seq, counts.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=seq.size(1))
        logits = self.head(out).squeeze(-1)  # [B, L]
        return S.from_sequences(logits, idx)
