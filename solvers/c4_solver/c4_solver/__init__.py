from pathlib import Path

from . import _c4_solver

# This finds the directory where this script is installed
# e.g., .../site-packages/c4_solver/
PACKAGE_ROOT = Path(__file__).parent.resolve()
BOOK_PATH = PACKAGE_ROOT / "7x6.book"
BOTTOM_MASK = 4432676798593


class Position:
    def __init__(self):
        pass

    @classmethod
    def from_key(cls, key):
        # External callers provide the c4_bitboard key format, which includes
        # the bottom-mask sentinel bits. Accept any scalar-like numeric type.
        key = int(key)
        key -= BOTTOM_MASK

        pos = cls()
        pos._pos = _c4_solver.Position(key)

        return pos

    @classmethod
    def from_seq(cls, seq: str):
        pos = cls()
        pos._pos = _c4_solver.Position()
        pos.play(seq)
        return pos

    def play(self, seq):
        self._pos.play(seq)

    @property
    def key(self):
        """Expose the external c4_bitboard key format."""
        return self._pos.key() + BOTTOM_MASK

    @property
    def raw_key(self):
        """Expose the underlying C++ compact key without the bottom mask."""
        return self._pos.key()

    @property
    def cpp(self):
        return self._pos


class Solver:
    def __init__(self):
        self._solver = _c4_solver.Solver()

        if BOOK_PATH.exists():
            self._solver.loadBook(str(BOOK_PATH))
        else:
            raise FileNotFoundError(f"Could not find opening book at {BOOK_PATH}")

    def solve(self, pos, weak: bool = False) -> int:
        return self._solver.solve(pos.cpp, weak)

    def solve_children(self, pos, weak: bool = False) -> int:
        return self._solver.analyze(pos.cpp, weak)
