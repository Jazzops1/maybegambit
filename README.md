# MaybeGambit

A small AlphaZero-style chess engine in Python that learns by playing itself.

It is built to be read: about 900 lines of Python plus one small HTML page,
no tricks, no external engine, no opening book. The network starts from random
weights and gets better only from self-play.

## Install

Python 3.10+ is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch picks CUDA automatically if you have an NVIDIA GPU, or Apple's MPS on
Apple Silicon. You can force a device with `--device cpu`.

## Train

```bash
python train.py
```

Each iteration plays a batch of games against itself, trains on the positions
it just produced, and saves to `checkpoints/latest.pt`. If that file exists,
training resumes from it automatically. Stop and restart whenever you like.

Defaults are deliberately small so you can watch it run. For a serious run,
give it more search and a bigger network:

```bash
python train.py --simulations 200 --blocks 6 --channels 96 \
                --games-per-iteration 50 --iterations 500
```

Useful flags:

| Flag | Meaning |
| --- | --- |
| `--simulations` | MCTS simulations per move (the main strength/cost knob) |
| `--games-per-iteration` | Self-play games generated per iteration |
| `--blocks`, `--channels` | Network size |
| `--epochs` | How many times the new data is trained on |
| `--batch-size`, `--learning-rate` | Usual training knobs |
| `--checkpoint` | Where to save/resume |
| `--device` | `auto`, `cpu`, `cuda`, or `mps` |

The replay buffer is **not** saved (it would be gigabytes). Resuming keeps the
weights and optimizer, and rebuilds the buffer from new games.

## Play

```bash
python play.py                     # you are white
python play.py --color black       # engine moves first
python play.py --sims 800          # let it think longer
python play.py --engine-vs-engine  # watch it play itself
```

Moves can be typed as SAN (`Nf3`) or UCI (`g1f3`, `e7e8q`).

## GUI

Prefer clicking to typing? Start the browser board:

```bash
python gui.py
```

It serves a page on `127.0.0.1` and opens it automatically. You get legal-move
dots, last-move and check highlights, the evaluation (always from White's
perspective), and the move list. Use the **White / Black / Watch** buttons to
switch sides or watch the engine play itself; changing modes starts a new game.
It uses the same checkpoint as `play.py` and needs no extra packages.

```bash
python gui.py --color black --sims 800
python gui.py --watch --sims 200
python gui.py --port 8001 --no-browser
```

## How it works

**1. The board as a tensor.** A position becomes 18 planes of 8x8: six piece
types for white, six for black, side to move, four castling rights, and the en
passant square (`game.py`).

**2. Moves as a fixed policy.** Every legal move is mapped to one of 64 × 73 =
4672 slots: 56 queen-like direction/distance slots, 8 knight slots, and 9
underpromotion slots per from-square. This lets the network output one logit
per possible move, and lets the tree mask out illegal ones.

**3. MCTS with PUCT.** For each move the engine runs `simulations` playouts.
Selection uses

```
score = Q + c_puct * P * sqrt(parent visits) / (1 + child visits)
```

where `P` is the network's prior for that move and `Q` is the average value
backed up from deeper in the tree. At the root of self-play games, Dirichlet
noise is mixed into the priors so the engine explores different openings
(`mcts.py`).

**4. The network.** A small residual network with two heads: a policy head
producing 4672 logits, and a value head producing one number in [-1, 1] for the
side to move (`network.py`).

**5. Learning from the search.** MCTS is the teacher. Self-play records the
visit distribution at each position as the policy target (moves the search
liked) and the final game result as the value target. Training minimizes

```
cross_entropy(search policy, network policy) + (game result - value)^2
```

That is the whole AlphaZero loop: search improves the network, the improved
network guides the next search (`selfplay.py`, `train.py`).

## What to expect

This will not become Stockfish. AlphaZero used thousands of TPUs and millions
of games; a single machine has far less compute. Realistically:

- after a few hours: it stops hanging pieces and starts developing pieces;
- after a few GPU-days: it can punish obvious mistakes and play like a decent
  casual player;
- real strength needs many more games, a bigger network, and more search.

Self-play is the bottleneck, not the training step. Increasing `--simulations`
makes each game slower but much more informative. A GPU helps mainly because
the network is evaluated thousands of times per game. As a rough guide, one
default iteration (20 games, 100 simulations/move) takes on the order of
10-20 minutes on a laptop CPU, less on a GPU.

## Files

| File | Purpose |
| --- | --- |
| `game.py` | Board encoding, move indexing, game-over rules |
| `network.py` | Policy + value ResNet |
| `mcts.py` | PUCT tree search |
| `selfplay.py` | Plays one self-play game, returns training examples |
| `train.py` | Self-play → train → save loop |
| `play.py` | Play against a checkpoint |
| `gui.py` | Local web server for the browser board |
| `gui.html` | The board, styles, and click handling |
| `config.py` | Default hyperparameters |

## Things to try

- **Tree reuse:** keep the chosen subtree between moves instead of rebuilding.
- **Parallel self-play:** run several games in worker processes, then batch
  their network calls. This is the biggest speed win.
- **Symmetry augmentation:** chess is not fully symmetric, but flipping the
  board left-to-right is a valid augmentation for most positions (castling
  rights must move too). Useful when data is scarce.
- **A UCI wrapper:** about 100 lines to plug the engine into any chess GUI.
- **Baselines:** play it against random moves and a simple material-greedy
  player to measure progress honestly.
