"""Train the RNN detector in the GhostGate self-play game (same attacker, exams and curriculum as the GNN).

    python -m ghostgate_rnn.train --git-sync          # resumable, backs up to the `checkpoints` branch
    python -m ghostgate_rnn.train --rnn-cell gru      # GRU instead of LSTM
    python -m ghostgate_rnn.train --help              # all options (shared ones come from ghostgate)
"""
from ghostgate import selfplay

from .model import RNNDetector


def add_args(ap):
    g = ap.add_argument_group("RNN detector")
    g.add_argument("--rnn-hid", type=int, default=64, help="hidden size per direction")
    g.add_argument("--rnn-layers", type=int, default=2, help="stacked recurrent layers")
    g.add_argument("--rnn-cell", choices=["lstm", "gru"], default="lstm")


def main(argv=None):
    selfplay.main(argv, add_args=add_args,
                  make_detector=lambda a: RNNDetector(hid=a.rnn_hid, layers=a.rnn_layers, cell=a.rnn_cell))


if __name__ == "__main__":
    main()
