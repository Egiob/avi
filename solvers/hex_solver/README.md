# Hex solver

Python bindings for the standalone MoHex DFPN solver. The package exactly
solves Hex positions when possible and can return a winning move.

## Installation

The build requires:

- Python 3.12 (the repository environment is `dp312`)
- a C++11 compiler
- CMake and Ninja
- `pybind11`
- Boost development libraries
- Berkeley DB development libraries

Install the package from the repository root with:

```bash
pip install ./solvers/hex_solver
```

For editable development installation:

```bash
pip install -e ./solvers/hex_solver
```

The package contains the native solver sources and its runtime pattern data;
it does not depend on the former `benzene-vanilla-cmake` directory.

## Usage

Boards are square NumPy arrays with the following encoding:

- `0`: empty cell
- `1`: player to move (Black)
- `2`: opponent (White)

```python
import numpy as np

import hex_solver

board = np.zeros((7, 7), dtype=np.int32)
value = hex_solver.solve(board)
move = hex_solver.best_action(board)
```

`solve(board)` returns:

- `1` if the player to move wins;
- `-1` if the opponent wins;
- `0` if the position is invalid or could not be solved.

The solver assumes that the player to move connects the top and bottom sides.
For the opposite orientation, transpose and swap the board encoding as needed.

`best_action(board)` returns a `(row, column)` pair. It returns a known winning
move when available and otherwise chooses a random legal move.