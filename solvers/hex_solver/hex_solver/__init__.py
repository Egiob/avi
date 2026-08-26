import numpy as np

from . import mohex_solver_ext

mohex_solver_ext._set_data_dir(__path__[0] + "/share")


cache = {}


def solve(board: np.ndarray) -> int:
    """Exactly solve a Hex position for the player to move."""
    board = board.astype(np.int32)
    board_key = board.tobytes().hex()

    if board_key in cache:
        return cache[board_key]

    score, _, _ = mohex_solver_ext.solve_position(board, 1)
    result = 0 if score == 0 else (-1 if score == 2 else 1)
    cache[board_key] = result
    return result


def best_action(board: np.ndarray) -> tuple[int, int]:
    """Return a winning move, or a random valid move if none is known."""
    board = board.astype(np.int32)
    score, row, col = mohex_solver_ext.solve_position(board, 1)

    if score == 1 and row != -1 and col != -1:
        return (row, col)

    valid_moves = np.argwhere(board == 0)
    if len(valid_moves) == 0:
        raise ValueError("No valid moves available.")

    np.random.shuffle(valid_moves)

    if score == 1:
        for move_row, move_col in valid_moves:
            next_board = board.copy()
            next_board[move_row, move_col] = 1

            opponent_board = np.zeros_like(next_board)
            opponent_board[next_board == 1] = 2
            opponent_board[next_board == 2] = 1
            if solve(opponent_board.T) == -1:
                return (int(move_row), int(move_col))

    return (int(valid_moves[0][0]), int(valid_moves[0][1]))
