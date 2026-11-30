"""Play MaybeGambit in a web browser.

Usage:
    python gui.py
    python gui.py --color black --sims 800
    python gui.py --watch --sims 200
    python gui.py --port 8001 --no-browser

Starts a small server on 127.0.0.1 and opens a board in your browser. The
page is plain HTML/CSS/JS in gui.html, so there is nothing extra to install.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import torch

from config import Config
from game import terminal_value
from mcts import MCTS
from network import Network, get_device


def parse_args():
    defaults = Config()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", default=defaults.checkpoint)
    parser.add_argument("--color", default="white", choices=["white", "black"])
    parser.add_argument("--watch", action="store_true",
                        help="start in engine-vs-engine mode")
    parser.add_argument("--sims", type=int, default=400)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open a browser tab automatically")
    return parser.parse_args()


def load_network(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    saved = checkpoint.get("config", {})
    network = Network(saved.get("blocks", 4), saved.get("channels", 64)).to(device)
    network.load_state_dict(checkpoint["model"])
    network.eval()
    return network, checkpoint.get("iteration", 0)


class Game:
    """One game, shared between the browser requests."""

    def __init__(self, network, device, config, mode, iteration):
        self.network = network
        self.device = device
        self.config = config
        self.iteration = iteration
        self.lock = threading.RLock()
        self._set_mode(mode)
        self._reset()

    def _set_mode(self, mode):
        if mode not in ("white", "black", "engine"):
            raise ValueError("mode must be white, black, or engine")
        self.mode = mode
        self.human_color = {"white": chess.WHITE, "black": chess.BLACK, "engine": None}[mode]

    def _reset(self):
        self.board = chess.Board()
        self.moves = []
        self.last = None
        self.eval = None

    def reset(self, mode=None):
        with self.lock:
            if mode is not None:
                self._set_mode(mode)
            self._reset()
            return self._snapshot()

    def state(self):
        with self.lock:
            return self._snapshot()

    def move(self, uci: str):
        """Apply the human's move. The engine move is a separate request."""
        with self.lock:
            if terminal_value(self.board) is not None:
                raise ValueError("the game is over")
            if self.human_color is None:
                raise ValueError("engine vs engine is running")
            if self.board.turn != self.human_color:
                raise ValueError("it is not your turn")

            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                raise ValueError("invalid move")
            if move not in self.board.legal_moves:
                raise ValueError("illegal move")

            self._push(move)
            return self._snapshot()

    def engine_move(self):
        with self.lock:
            if terminal_value(self.board) is not None:
                return self._snapshot()
            if self.human_color is not None and self.board.turn == self.human_color:
                return self._snapshot()  # already moved; nothing to do
            self._play_engine()
            return self._snapshot()

    def _play_engine(self):
        turn = self.board.turn
        mcts = MCTS(self.network, self.device, self.config.c_puct,
                    self.config.dirichlet_alpha, self.config.dirichlet_fraction)
        root = mcts.search(self.board, self.config.simulations)
        best = max(root.children, key=lambda child: child.visits)
        # Store the eval from White's perspective so it never flips orientation.
        self.eval = round(best.q if turn == chess.WHITE else -best.q, 2)
        self._push(best.move)

    def _push(self, move):
        san = self.board.san(move)
        self.board.push(move)
        self.moves.append(san)
        self.last = move.uci()

    def _snapshot(self):
        outcome = self.board.outcome(claim_draw=True)
        finished = terminal_value(self.board) is not None
        human_turn = self.human_color is not None and self.board.turn == self.human_color

        if not finished:
            if self.human_color is None:
                status = "Watching"
            elif human_turn:
                status = "Your move"
            else:
                status = "Engine to move"
        elif outcome and outcome.termination == chess.Termination.CHECKMATE:
            if self.human_color is None:
                winner = "White" if outcome.winner == chess.WHITE else "Black"
                status = f"Checkmate — {winner} wins"
            elif outcome.winner == self.human_color:
                status = "Checkmate — you win"
            else:
                status = "Checkmate — engine wins"
        else:
            reason = outcome.termination.name.replace("_", " ").lower() if outcome else "draw"
            status = f"Draw — {reason}"

        engine_turn = not finished and not human_turn
        return {
            "fen": self.board.fen(),
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "mode": self.mode,
            "human": None if self.human_color is None else self.mode,
            "orientation": "black" if self.mode == "black" else "white",
            "iteration": self.iteration,
            "engine_turn": engine_turn,
            "legal": [move.uci() for move in self.board.legal_moves] if human_turn and not finished else [],
            "moves": list(self.moves),
            "last": self.last,
            "eval": self.eval,
            "result": self.board.result(claim_draw=True) if finished else None,
            "reason": outcome.termination.name if finished and outcome else None,
            "check": self.board.is_check(),
            "status": status,
        }


def make_handler(game: Game, page: bytes):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/state":
                self._json(game.state())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if self.path == "/move":
                try:
                    data = self._read_json()
                    self._json(game.move(str(data.get("uci", ""))))
                except ValueError as error:
                    self._json({"error": str(error)}, 400)
            elif self.path == "/engine":
                try:
                    self._json(game.engine_move())
                except ValueError as error:
                    self._json({"error": str(error)}, 400)
            elif self.path == "/new":
                try:
                    data = self._read_json()
                    mode = data.get("mode") if isinstance(data, dict) else None
                    self._json(game.reset(mode))
                except ValueError as error:
                    self._json({"error": str(error)}, 400)
            else:
                self._json({"error": "not found"}, 404)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(length) or b"{}")

        def _json(self, data, status=200):
            body = json.dumps(data).encode()
            self._send(status, body, "application/json")

        def _send(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return Handler


def main():
    args = parse_args()
    if not os.path.exists(args.checkpoint):
        raise SystemExit(f"no checkpoint at {args.checkpoint} - run python train.py first")

    page_path = Path(__file__).with_name("gui.html")
    if not page_path.exists():
        raise SystemExit(f"missing {page_path}")

    device = get_device(args.device)
    network, iteration = load_network(args.checkpoint, device)
    mode = "engine" if args.watch else args.color

    config = Config()
    config.simulations = args.sims
    game = Game(network, device, config, mode, iteration)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(game, page_path.read_bytes()))
    except OSError as error:
        raise SystemExit(f"cannot listen on port {args.port}: {error}\nTry --port 8001.")

    url = f"http://127.0.0.1:{args.port}/"
    label = "engine vs engine" if mode == "engine" else f"you are {mode}"
    print(f"MaybeGambit GUI: {url}")
    print(f"iteration {iteration} | {label} | {args.sims} simulations/move")
    print("Press Ctrl-C to stop.")

    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
