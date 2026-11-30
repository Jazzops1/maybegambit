"""Board encoding, move indexing, and game results.

All python-chess specifics live here. The rest of the project only deals
with numpy arrays and integer move indices, which keeps the learning code
easy to read.
"""

from __future__ import annotations

import chess
import numpy as np

# Input tensor: 18 planes of 8x8.
#   0-5    white pawn, knight, bishop, rook, queen, king
#   6-11   black pawn, knight, bishop, rook, queen, king
#   12     side to move (1.0 if white)
#   13-16  castling rights (white kingside, white queenside,
#          black kingside, black queenside)
#   17     en passant target square
NUM_PLANES = 18

# AlphaZero-style move encoding: 73 slots per from-square.
#   0-55   8 directions x 7 distances (queen-like moves, including castling)
#   56-63  8 knight moves
#   64-72  9 underpromotions (3 directions x knight/bishop/rook)
POLICY_SIZE = 64 * 73

_PIECE_PLANES = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}

# Rank/file deltas, ordered so the index into the list is the policy slot.
_QUEEN_DIRECTIONS = (
    (1, 0), (1, 1), (0, 1), (-1, 1),
    (-1, 0), (-1, -1), (0, -1), (1, -1),
)
_KNIGHT_DIRECTIONS = (
    (1, 2), (2, 1), (2, -1), (1, -2),
    (-1, -2), (-2, -1), (-2, 1), (-1, 2),
)
_UNDERPROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)


def encode_board(board: chess.Board) -> np.ndarray:
    """Return the 18x8x8 float32 input tensor for a position (white's view)."""
    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)

    for square, piece in board.piece_map().items():
        row, col = divmod(square, 8)
        offset = 0 if piece.color == chess.WHITE else 6
        planes[offset + _PIECE_PLANES[piece.piece_type], row, col] = 1.0

    if board.turn == chess.WHITE:
        planes[12, :, :] = 1.0

    castling_rights = (
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    )
    for i, has_right in enumerate(castling_rights):
        if has_right:
            planes[13 + i, :, :] = 1.0

    if board.ep_square is not None:
        row, col = divmod(board.ep_square, 8)
        planes[17, row, col] = 1.0

    return planes


def move_to_index(move: chess.Move) -> int:
    """Map a legal move to one of the 64*73 policy slots."""
    from_row, from_col = divmod(move.from_square, 8)
    to_row, to_col = divmod(move.to_square, 8)
    d_row, d_col = to_row - from_row, to_col - from_col

    if move.promotion in _UNDERPROMOTIONS:
        # Underpromotions always move one rank and at most one file.
        plane = 64 + (d_col + 1) * 3 + _UNDERPROMOTIONS.index(move.promotion)
    elif (abs(d_row), abs(d_col)) in ((1, 2), (2, 1)):
        plane = 56 + _KNIGHT_DIRECTIONS.index((d_row, d_col))
    else:
        distance = max(abs(d_row), abs(d_col))
        direction = (d_row // distance, d_col // distance)
        plane = _QUEEN_DIRECTIONS.index(direction) * 7 + distance - 1

    return move.from_square * 73 + plane


def legal_moves(board: chess.Board) -> dict[int, chess.Move]:
    """Return {policy index: move} for every legal move in the position."""
    return {move_to_index(move): move for move in board.legal_moves}


def terminal_value(board: chess.Board) -> float | None:
    """Value for the side to move if the game is over, otherwise None.

    Checkmate is -1 (the side to move lost); all draws are 0.
    """
    if board.is_checkmate():
        return -1.0
    if (board.is_stalemate() or board.is_insufficient_material()
            or board.is_fifty_moves() or board.is_repetition(3)):
        return 0.0
    return None


def game_winner(board: chess.Board) -> bool | None:
    """Winner of a finished game (chess.WHITE / chess.BLACK), or None for a draw."""
    if board.is_checkmate():
        return chess.WHITE if board.turn == chess.BLACK else chess.BLACK
    return None
