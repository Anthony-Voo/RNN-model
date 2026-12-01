# GhostGate RNN: recurrent (LSTM/GRU) hardware-trojan detector

This is the **RNN** contender in a three-way comparison: GNN vs. CNN vs. RNN, all finding hardware trojans in gate-level netlists. The circuits, trojans, self-play attacker, exams, curriculum and auto-backup all come from the shared [`ghostgate`](https://github.com/Anthony-Voo/self-testing-model) package. Only the detector differs, so the comparison is fair.

## How the RNN sees a chip
* The netlist is read **like a sentence**: gates in topological order (inputs first, outputs last), each carrying its features plus a summary of what feeds it and what it feeds.
* A **2-layer bidirectional LSTM** (or GRU with `--rnn-cell gru`) reads the whole circuit forwards and backwards. Each gate's score can draw on everything upstream and downstream of it, not just nearby gates.
* Output: one trojan score per gate.

**Fair-comparison guarantees** are checked in `tests/test_model.py`:
* Renumbering the gates doesn't change any prediction. Inserted trojan gates have the highest numbers, so numbering must not leak the answer.
* Batching gives identical results to running each circuit alone.

## Run
```bash
git clone https://github.com/Anthony-Voo/RNN-model && cd RNN-model
```
```bash
pip install -r requirements.txt
```
```bash
python -m ghostgate_rnn.train --run-dir runs/default --git-sync
```
* `--git-sync` backs up to this repo's `checkpoints` branch every 30 min and resumes from it.
* Model size options: `--rnn-hid`, `--rnn-layers`, `--rnn-cell lstm|gru`.
* Shared options: `--threads`, `--eval-every`, and so on. See `python -m ghostgate_rnn.train --help`.
* Tests: `python -m tests.test_model`.

## Compare against the GNN and RNN
From any folder where all three packages are installed:
```bash
python -m ghostgate.compare --level 4 gnn=PATH/self-testing-model/runs/default/best.pt cnn=PATH/CNN-model/runs/default/best.pt rnn=runs/default/best.pt
```
Results are broken down by area:
* false alarms on clean chips,
* random, stealthy and camouflaged trojans,
* trojans from each run's own trained attacker (`--attackers ...`),
* speed.
