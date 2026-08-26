# Approximate value iteration in selfplay

This repository contains the minimal training and evaluation implementation
for the paper, together with the configuration files, benchmark data, solver
packages, and MiniZero translation tests.

## Installation

Install the core training and evaluation package with:

```bash
pip install .
```

Optional capabilities are available as extras: `accelerated` (Triton GPU
kernels), `minizero` (PyTorch/TorchAX checkpoint translation), `notebook`
(interactive visualisation), `wandb`, and `test`. For example:

```bash
pip install '.[minizero,test]'
```

The C4 and Hex oracle bindings are separate native packages; install them
from their respective directories in `solvers/` when oracle evaluation is
needed.

## Training

Training is launched with an algorithm, configuration, and experiment name:

```bash
python train.py avi c4 my-experiment
python train.py az hex7x7 my-experiment
```

Configuration overrides use OmegaConf dot-list syntax:

```bash
python train.py avi c4 my-experiment train.lr=1e-4 global.seed=1
```

Checkpoints are written under `ckpts/<algorithm>/<experiment>/<run>/`.

## Evaluation

Evaluate a saved Equinox checkpoint independently of training:

```bash
python evaluate.py CONFIG CHECKPOINT_PATH --mode MODE
```

Evaluation configs live under `config/eval/`. Copy `config/eval/sample.toml`,
adapt the environment and network architecture to the checkpoint, and pass
the config filename without the `.toml` suffix. The supported modes are `dataset`, `oracle` and `head-to-head`.


## Datasets

The repository includes the benchmark data under `data/`. Go and Othello
opening positions are generated deterministically at evaluation time.

## Solvers (oracle)

Solvers sources are located under `solvers/`. The C4 and Hex solvers are implemented in C++ and wrapped with Python bindings. Requirements and installation instructions are provided in the corresponding `README.md` files.

## Minizero

Go(9x9) and Othello support comparaison with the MiniZero implementation, as no oracles are available for these games. The MiniZero implementation is located under `avi/minizero/`. Models should be place under `models/minizero/`.

To download the equinox checkpoints (that we translated from PyTorch).

```bash
wget https://project.inria.fr/avigame/files/2026/08/go_9x9_az_n200.eqx_.zip

wget https://project.inria.fr/avigame/files/2026/08/othello_az_n200.eqx_.zip
```

To download the original PyTorch checkpoints from MiniZero.

```bash
wget -O- https://rlg.iis.sinica.edu.tw/papers/minizero/assets/models/go_9x9.tar.gz | tar -xz go_9x9_az_n200.pt


wget -O- https://rlg.iis.sinica.edu.tw/papers/minizero/assets/models/othello_8x8.tar.gz | tar -xz othello_az_n200.pt
```

There is a test validating the Jax port is correct.
