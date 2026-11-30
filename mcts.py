"""Monte Carlo tree search guided by the network (PUCT, as in AlphaZero).

The search does not store board copies in the tree. Instead it mutates one
board while walking down and back up, which keeps the code short.
"""

from __future__ import annotations

import math

import chess
import numpy as np
import torch

from game import encode_board, legal_moves, terminal_value


class Node:
    __slots__ = ("parent", "move", "prior", "children", "visits", "value_sum")

    def __init__(self, prior: float = 0.0, parent: "Node | None" = None,
                 move: chess.Move | None = None):
        self.parent = parent
        self.move = move
        self.prior = prior
        self.children: list[Node] = []
        self.visits = 0
        self.value_sum = 0.0

    @property
    def q(self) -> float:
        """Average value from the perspective of the player who made the move."""
        return self.value_sum / self.visits if self.visits else 0.0


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


class MCTS:
    def __init__(self, network, device, c_puct: float = 1.5,
                 dirichlet_alpha: float = 0.3, dirichlet_fraction: float = 0.25):
        self.network = network
        self.device = device
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_fraction = dirichlet_fraction

    @torch.no_grad()
    def _evaluate(self, board: chess.Board) -> tuple[np.ndarray, float]:
        tensor = torch.from_numpy(encode_board(board)).unsqueeze(0).to(self.device)
        logits, value = self.network(tensor)
        return logits[0].cpu().numpy(), float(value.item())

    def _expand(self, node: Node, board: chess.Board, logits: np.ndarray) -> None:
        moves = legal_moves(board)
        indices = np.fromiter(moves.keys(), dtype=np.int64, count=len(moves))
        priors = _softmax(logits[indices])
        node.children = [
            Node(prior=float(prior), parent=node, move=move)
            for prior, move in zip(priors, moves.values())
        ]

    def _select(self, node: Node) -> Node:
        """Pick the child with the highest PUCT score."""
        exploration = math.sqrt(node.visits)
        best_score = -math.inf
        best = None
        for child in node.children:
            score = child.q + self.c_puct * child.prior * exploration / (1 + child.visits)
            if score > best_score:
                best_score, best = score, child
        return best

    def _simulate(self, board: chess.Board, node: Node) -> float:
        """One simulation. Returns a value for the player to move at `node`."""
        child = self._select(node)
        board.push(child.move)

        value = terminal_value(board)
        if value is None:
            if child.children:
                value = self._simulate(board, child)
            else:
                logits, value = self._evaluate(board)
                self._expand(child, board, logits)
        board.pop()

        child.visits += 1
        child.value_sum -= value  # `value` is from the opponent's perspective
        return -value

    def search(self, board: chess.Board, simulations: int, add_noise: bool = False) -> Node:
        """Run `simulations` playouts from `board` and return the root node."""
        root = Node()
        logits, _ = self._evaluate(board)
        self._expand(root, board, logits)

        if add_noise and root.children:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(root.children))
            for child, eta in zip(root.children, noise):
                child.prior = ((1 - self.dirichlet_fraction) * child.prior
                               + self.dirichlet_fraction * eta)

        root.visits = 1
        for _ in range(simulations):
            self._simulate(board, root)
            root.visits += 1

        return root


def move_probabilities(root: Node, temperature: float) -> tuple[list[chess.Move], np.ndarray]:
    """Turn root visit counts into a move distribution.

    temperature=0 plays the most visited move; higher values add randomness.
    """
    moves = [child.move for child in root.children]
    counts = np.array([child.visits for child in root.children], dtype=np.float64)

    if temperature == 0 or counts.sum() == 0:
        probs = np.zeros(len(counts))
        probs[int(np.argmax(counts))] = 1.0
    else:
        counts = counts ** (1.0 / temperature)
        probs = counts / counts.sum()

    return moves, probs
