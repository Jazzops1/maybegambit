"""Self-play: the engine plays a game against itself and records examples."""

from __future__ import annotations

import chess
import numpy as np

from game import POLICY_SIZE, encode_board, game_winner, move_to_index, terminal_value
from mcts import MCTS, move_probabilities


def play_game(network, device, config):
    """Play one game of self-play.

    Returns (examples, winner, plies), where each example is
    (board_planes, policy_target, value_target) and value is from the
    perspective of the player to move in that position.
    """
    board = chess.Board()
    mcts = MCTS(network, device, config.c_puct,
                config.dirichlet_alpha, config.dirichlet_fraction)

    history = []  # (planes, policy, side_to_move)
    ply = 0

    while terminal_value(board) is None and ply < config.max_moves:
        root = mcts.search(board, config.simulations, add_noise=True)
        temperature = 1.0 if ply < config.temperature_plies else 0.0
        moves, probs = move_probabilities(root, temperature)

        policy = np.zeros(POLICY_SIZE, dtype=np.float32)
        for move, prob in zip(moves, probs):
            policy[move_to_index(move)] = prob
        history.append((encode_board(board), policy, board.turn))

        move = moves[int(np.random.choice(len(moves), p=probs))]
        board.push(move)
        ply += 1

    winner = game_winner(board)
    examples = [
        (planes, policy,
         0.0 if winner is None else (1.0 if winner == turn else -1.0))
        for planes, policy, turn in history
    ]
    return examples, winner, len(history)
