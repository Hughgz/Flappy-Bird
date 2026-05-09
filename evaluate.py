"""Evaluate a trained Flappy Bird agent.

Usage:
    python evaluate.py                       # play visually with default weights
    python evaluate.py --weights report/best_weights.npy
    python evaluate.py --episodes 5 --no-render   # benchmark only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from game import FlappyBirdGame, GameConfig, VisionExtractor, render_frame
from neural_network import NeuralNetwork


def play(weights_path: Path, hidden: int, render: bool, episodes: int,
         max_frames: int, seed: int | None, use_vision: bool = False) -> None:
    layer_sizes = (5, hidden, 1)
    nn = NeuralNetwork(layer_sizes=layer_sizes)
    nn.set_params(np.load(weights_path))

    scores = []
    frames_list = []
    for ep in range(episodes):
        game = FlappyBirdGame(
            config=GameConfig(),
            render=render,
            seed=(seed + ep) if seed is not None else None,
        )
        ve = VisionExtractor(config=game.config) if use_vision else None
        if render:
            import pygame  # noqa: F401  (only needed when rendering)
        for _ in range(max_frames):
            if render:
                # Pump events so the OS treats the window as responsive.
                import pygame
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        game.alive = False
                if not game.alive:
                    break
            if use_vision:
                state = ve(render_frame(game))
            else:
                state = game.get_state()
            action = nn.act(state)
            _, _, done = game.step(action)
            if render:
                game.draw()
            if done:
                break
        scores.append(game.score)
        frames_list.append(game.frames)
        print(f"episode {ep + 1}: score={game.score} frames={game.frames}")
        game.close()

    print("-" * 40)
    print(f"mean score:  {np.mean(scores):.2f}")
    print(f"max score:   {max(scores)}")
    print(f"mean frames: {np.mean(frames_list):.1f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=str, default="report/best_weights.npy")
    p.add_argument("--hidden", type=int, default=8)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--max-frames", type=int, default=20000)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--use-vision", action="store_true",
                   help="use CV-extracted features (must match training)")
    args = p.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise SystemExit(f"weights file not found: {weights_path}\n"
                         "Run train.py first.")

    play(
        weights_path=weights_path,
        hidden=args.hidden,
        render=not args.no_render,
        episodes=args.episodes,
        max_frames=args.max_frames,
        seed=args.seed,
        use_vision=args.use_vision,
    )


if __name__ == "__main__":
    main()
