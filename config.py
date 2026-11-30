"""All the knobs in one place.

train.py exposes the important ones as command-line flags, so editing this
file is optional. play.py uses the same defaults for MCTS.
"""

from dataclasses import dataclass


@dataclass
class Config:
    # Network
    blocks: int = 4          # residual blocks
    channels: int = 64       # channels per conv layer

    # MCTS / self-play
    simulations: int = 100   # MCTS simulations per move
    c_puct: float = 1.5      # how much to explore vs. trust the value head
    dirichlet_alpha: float = 0.3
    dirichlet_fraction: float = 0.25   # noise mixed into root priors
    temperature_plies: int = 20        # randomize openings, then play best
    max_moves: int = 300               # longer games are scored as draws

    # Training
    iterations: int = 100
    games_per_iteration: int = 20
    epochs_per_iteration: int = 2      # passes over the new self-play data
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    buffer_size: int = 100_000         # replay buffer capacity (positions)

    # Bookkeeping
    checkpoint: str = "checkpoints/latest.pt"
    seed: int = 0
