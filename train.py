"""Train MaybeGambit by playing against itself.

Usage:
    python train.py                                    # defaults, resumable
    python train.py --simulations 200 --games-per-iteration 50
    python train.py --iterations 500 --blocks 6 --channels 96
    python train.py --device cpu                       # override auto-detect

Every iteration: play games against itself with the current network, then
train on the positions it just generated. Progress is saved to
checkpoints/latest.pt and picked up automatically next time.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from collections import deque
from dataclasses import asdict

import chess
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import Config
from network import Network, get_device
from selfplay import play_game


def parse_args():
    defaults = Config()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--iterations", type=int, default=defaults.iterations)
    parser.add_argument("--games-per-iteration", type=int, default=defaults.games_per_iteration)
    parser.add_argument("--simulations", type=int, default=defaults.simulations)
    parser.add_argument("--blocks", type=int, default=defaults.blocks)
    parser.add_argument("--channels", type=int, default=defaults.channels)
    parser.add_argument("--epochs", type=int, default=defaults.epochs_per_iteration,
                        help="passes over the newly generated data")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--buffer-size", type=int, default=defaults.buffer_size)
    parser.add_argument("--checkpoint", default=defaults.checkpoint)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--seed", type=int, default=defaults.seed)
    return parser.parse_args()


def train_on_batch(network, optimizer, batch, device):
    planes = torch.from_numpy(np.stack([sample[0] for sample in batch])).to(device)
    target_policy = torch.from_numpy(np.stack([sample[1] for sample in batch])).to(device)
    target_value = torch.tensor([sample[2] for sample in batch],
                                dtype=torch.float32, device=device)

    logits, value = network(planes)
    policy_loss = -(target_policy * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    value_loss = F.mse_loss(value, target_value)
    loss = policy_loss + value_loss

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
    optimizer.step()

    return policy_loss.item(), value_loss.item()


def main():
    args = parse_args()
    config = Config(
        blocks=args.blocks,
        channels=args.channels,
        simulations=args.simulations,
        iterations=args.iterations,
        games_per_iteration=args.games_per_iteration,
        epochs_per_iteration=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        checkpoint=args.checkpoint,
        seed=args.seed,
    )

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    device = get_device(args.device)
    network = Network(config.blocks, config.channels).to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    buffer: deque = deque(maxlen=config.buffer_size)
    start_iteration = 0

    if os.path.exists(config.checkpoint):
        checkpoint = torch.load(config.checkpoint, map_location=device, weights_only=False)
        network.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_iteration = checkpoint["iteration"] + 1
        print(f"resumed {config.checkpoint} at iteration {start_iteration}")

    os.makedirs(os.path.dirname(config.checkpoint) or ".", exist_ok=True)
    print(f"device: {device}")
    print(f"network: {config.blocks} blocks x {config.channels} channels")
    print(f"self-play: {config.simulations} simulations/move, "
          f"{config.games_per_iteration} games/iteration")

    for iteration in range(start_iteration, config.iterations):
        started = time.time()

        # 1. Self-play with the current network.
        network.eval()
        results = {"1-0": 0, "0-1": 0, "draw": 0}
        new_positions = 0
        for _ in tqdm(range(config.games_per_iteration), desc="self-play", leave=False):
            examples, winner, _ = play_game(network, device, config)
            buffer.extend(examples)
            new_positions += len(examples)
            if winner is None:
                results["draw"] += 1
            elif winner == chess.WHITE:
                results["1-0"] += 1
            else:
                results["0-1"] += 1

        # 2. Train on random positions from the replay buffer.
        network.train()
        losses = []
        if buffer:
            batch_size = min(config.batch_size, len(buffer))
            steps = max(1, new_positions * config.epochs_per_iteration // batch_size)
            for _ in tqdm(range(steps), desc="training", leave=False):
                batch = random.sample(buffer, batch_size)
                losses.append(train_on_batch(network, optimizer, batch, device))

        # 3. Save.
        torch.save(
            {
                "model": network.state_dict(),
                "optimizer": optimizer.state_dict(),
                "iteration": iteration,
                "config": asdict(config),
            },
            config.checkpoint,
        )

        policy_loss = np.mean([loss[0] for loss in losses])
        value_loss = np.mean([loss[1] for loss in losses])
        elapsed = time.time() - started
        print(
            f"iter {iteration:3d} | "
            f"{results['1-0']}-{results['draw']}-{results['0-1']} (W-D-L) | "
            f"{new_positions} new positions | buffer {len(buffer)} | "
            f"policy loss {policy_loss:.3f} | value loss {value_loss:.3f} | "
            f"{elapsed:.0f}s"
        )


if __name__ == "__main__":
    main()
