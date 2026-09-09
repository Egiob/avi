# Connect Four solver

Python bindings for an exact 7×6 Connect Four solver. The package uses the
Pascal Pons opening book to accelerate solving.

## Installation

The build requires:

- Python 3.12 (the repository environment is `dp312`)
- a C++11 compiler
- CMake and Ninja
- `pybind11`

The `7x6.book` opening book is not included in this repository. Download the
full book from the
[official Pascal Pons release](https://github.com/PascalPons/connect4/releases/tag/book)
before building the package:

```bash
curl -L https://github.com/PascalPons/connect4/releases/download/book/7x6.book \
  -o solvers/c4_solver/7x6.book
```

Then install the package from the repository root:

```bash
pip install ./solvers/c4_solver
```

For editable development installation:

```bash
pip install -e ./solvers/c4_solver
```

The downloaded book is bundled into the wheel. The solver raises
`FileNotFoundError` if the book is missing from the installed package.

## Usage

Positions can be created from a sequence of played columns or from the compact
Connect Four position key format:

```python
from c4_solver import Position, Solver

position = Position.from_seq("445566")
solver = Solver()

result = solver.solve(position)
children = solver.solve_children(position)
```

`Position.from_seq()` accepts a string of column numbers (`1` through `7`),
ordered from the first move to the latest move. `Position.from_key()` accepts
the external `c4_bitboard` key format. The `key` property returns that external
format, while `raw_key` returns the underlying C++ key.

`Solver.solve(position, weak=False)` returns the exact result for the position.
Set `weak=True` to use the solver’s weak-solving mode. `solve_children()`
analyzes the child positions using the same optional mode.

The underlying native module is also available as `c4_solver._c4_solver`, but
the `Position` and `Solver` wrappers are the recommended interface.
