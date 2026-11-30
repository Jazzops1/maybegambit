"""Play against the trained engine, or watch it play itself.

Usage:
    python play.py                          # you are white
    python play.py --color black            # engine moves first
    python play.py --sims 800               # think longer
    python play.py --engine-vs-engine       # watch two engines play

Moves can be entered as SAN (Nf3) or UCI (g1f3, e7e8q for promotions).
"""

from __future__ import annotations

import argparse
import os
import time

import chess
import torch

from config import Config
from game import terminal_value
from mcts import MCTS
from network import Network, get_device


def load_network(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    saved = checkpoint.get("config", {})
    network = Network(saved.get("blocks", 4), saved.get("channels", 64)).to(device)
    network.load_state_dict(checkpoint["model"])
    network.eval()
    return network, checkpoint.get("iteration", 0)


def engine_move(network, board, device, config):
    mcts = MCTS(network, device, config.c_puct,
                config.dirichlet_alpha, config.dirichlet_fraction)
    started = time.time()
    root = mcts.search(board, config.simulations)
    elapsed = time.time() - started

    best = max(root.children, key=lambda child: child.visits)
    print(f"engine: {board.san(best.move)}  "
          f"(eval {best.q:+.2f}, {root.visits - 1} sims, {elapsed:.1f}s)")
    return best.move


def human_move(board):
    while True:
        text = input("your move (SAN or UCI, 'quit' to stop): ").strip()
        if text.lower() in ("quit", "exit"):
            return None

        for parse in (chess.Move.from_uci, board.parse_san):
            try:
                move = parse(text)
            except ValueError:
                continue
            if move in board.legal_moves:
                return move
        print("that is not a legal move")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", default=Config().checkpoint)
    parser.add_argument("--color", default="white", choices=["white", "black"])
    parser.add_argument("--sims", type=int, default=400)
    parser.add_argument("--engine-vs-engine", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        raise SystemExit(f"no checkpoint at {args.checkpoint} - run python train.py first")

    device = get_device(args.device)
    network, iteration = load_network(args.checkpoint, device)

    config = Config()
    config.simulations = args.sims
    human = chess.BLACK if args.color == "black" else chess.WHITE

    print(f"loaded iteration {iteration} on {device} "
          f"({args.sims} simulations per move)")

    board = chess.Board()
    while terminal_value(board) is None:
        print()
        print(board)
        print()

        if not args.engine_vs_engine and board.turn == human:
            move = human_move(board)
            if move is None:
                print("bye")
                return
            print(f"you: {board.san(move)}")
        else:
            move = engine_move(network, board, device, config)

        board.push(move)

    print()
    print(board)
    print()
    print(f"result: {board.result(claim_draw=True)}")
    print("checkmate" if board.is_checkmate() else "draw")


if __name__ == "__main__":
    main()
