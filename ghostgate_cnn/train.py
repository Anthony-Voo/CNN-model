"""Train the CNN detector in the GhostGate self-play game (same attacker, exams and curriculum as the GNN).

    python -m ghostgate_cnn.train --git-sync          # resumable, backs up to the `checkpoints` branch
    python -m ghostgate_cnn.train --help              # all options (shared ones come from ghostgate)
"""
from ghostgate import selfplay

from .model import CNNDetector


def add_args(ap):
    g = ap.add_argument_group("CNN detector")
    g.add_argument("--cnn-hid", type=int, default=96, help="channels")
    g.add_argument("--cnn-blocks", type=int, default=8, help="residual conv blocks")
    g.add_argument("--cnn-kernel", type=int, default=5, help="kernel size (odd)")
    g.add_argument("--cnn-wire", type=int, default=0,
                   help="wire layers (0 = plain CNN). Must match the checkpoint being resumed: a plain run is "
                        "upgraded with ghostgate_cnn.finetune, not by changing this flag")

    g.add_argument("--cnn-regs", type=int, default=0,
                   help="1 = register-aware CNN. Like --cnn-wire, it must match the checkpoint being resumed")


def main(argv=None):
    selfplay.main(argv, add_args=add_args,
                  make_detector=lambda a: CNNDetector(hid=a.cnn_hid, blocks=a.cnn_blocks, kernel=a.cnn_kernel,
                                                      wire=a.cnn_wire, regs=a.cnn_regs))


if __name__ == "__main__":
    main()
