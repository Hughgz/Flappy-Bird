"""Train a neural-network agent to play Flappy Bird with a Genetic Algorithm.

Usage:
    python train.py                       # default settings
    python train.py --generations 80 --population 60
    python train.py --render-best         # show pygame window for best each gen
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from ga_or_pso import GAConfig, GeneticAlgorithm
from game import FlappyBirdGame, GameConfig, VisionExtractor, render_frame
from neural_network import NeuralNetwork


def evaluate_individual(weights: np.ndarray,
                        layer_sizes: tuple,
                        episodes: int,
                        max_frames: int,
                        seeds: list[int],
                        use_vision: bool = False) -> float:
    """Run `episodes` headless games and return the mean fitness.

    Fitness = 0.1 * frames_survived + 5 * pipes_passed - 1 (death)
              (the per-frame and per-pipe rewards are emitted by the env).
    Multiple seeds reduce noise from the random pipe layout.
    """
    nn = NeuralNetwork(layer_sizes=layer_sizes)
    nn.set_params(weights)
    total = 0.0
    for ep in range(episodes):
        seed = seeds[ep % len(seeds)]
        game = FlappyBirdGame(config=GameConfig(), render=False, seed=seed)
        ve = VisionExtractor(config=game.config) if use_vision else None
        cumulative = 0.0
        for _ in range(max_frames):
            if use_vision:
                state = ve(render_frame(game))
            else:
                state = game.get_state()
            action = nn.act(state)
            _, reward, done = game.step(action)
            cumulative += reward
            if done:
                break
        total += cumulative
    return total / episodes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--generations", type=int, default=40)
    p.add_argument("--population", type=int, default=50)
    p.add_argument("--episodes", type=int, default=3,
                   help="games per individual per generation (averaged)")
    p.add_argument("--max-frames", type=int, default=3000)
    p.add_argument("--elitism", type=int, default=4)
    p.add_argument("--tournament", type=int, default=4)
    p.add_argument("--mutation-rate", type=float, default=0.08)
    p.add_argument("--mutation-sigma", type=float, default=0.4)
    p.add_argument("--crossover-rate", type=float, default=0.8)
    p.add_argument("--hidden", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="report")
    p.add_argument("--target-fitness", type=float, default=None,
                   help="early stop if best fitness exceeds this value")
    p.add_argument("--use-vision", action="store_true",
                   help="feed CV-extracted features (from rendered frame) "
                        "to the NN instead of internal game state")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_cv" if args.use_vision else ""
    weights_path = out_dir / f"best_weights{suffix}.npy"
    history_path = out_dir / f"history{suffix}.json"
    plot_path = out_dir / f"fitness{suffix}.png"

    layer_sizes = (5, args.hidden, 1)
    template = NeuralNetwork(layer_sizes=layer_sizes)
    print(f"Network: {layer_sizes}  ({template.num_params} params)")

    rng = np.random.default_rng(args.seed)

    def fitness_fn(weights: np.ndarray) -> float:
        # Pick a fresh batch of seeds each call so individuals don't overfit
        # to one pipe sequence.
        seeds = [int(x) for x in rng.integers(0, 1_000_000, size=args.episodes)]
        return evaluate_individual(weights, layer_sizes,
                                   args.episodes, args.max_frames, seeds,
                                   use_vision=args.use_vision)

    ga = GeneticAlgorithm(
        config=GAConfig(
            population_size=args.population,
            num_params=template.num_params,
            elitism=args.elitism,
            tournament_size=args.tournament,
            crossover_rate=args.crossover_rate,
            mutation_rate=args.mutation_rate,
            mutation_sigma=args.mutation_sigma,
            seed=args.seed,
        ),
        fitness_fn=fitness_fn,
    )

    print(f"Population: {args.population}  Generations: {args.generations}")
    print("-" * 60)
    start = time.time()
    for gen in range(args.generations):
        gen_start = time.time()
        ga.evaluate()
        record = ga.step()
        elapsed = time.time() - gen_start
        print(f"gen {gen:3d}  best={record['best']:8.2f}  "
              f"mean={record['mean']:7.2f}  "
              f"median={record['median']:7.2f}  "
              f"worst={record['worst']:7.2f}  ({elapsed:.1f}s)")
        # Save best so far each generation in case of interruption.
        if ga.best_individual is not None:
            np.save(weights_path, ga.best_individual)
        if args.target_fitness is not None and ga.best_fitness >= args.target_fitness:
            print(f"target fitness {args.target_fitness} reached — stopping early")
            break
    total_time = time.time() - start

    # Final save and metadata.
    if ga.best_individual is not None:
        np.save(weights_path, ga.best_individual)
    with open(history_path, "w") as f:
        json.dump({
            "history": ga.history,
            "best_fitness": ga.best_fitness,
            "training_time_seconds": total_time,
            "args": vars(args),
            "layer_sizes": list(layer_sizes),
        }, f, indent=2)

    print("-" * 60)
    print(f"best fitness: {ga.best_fitness:.2f}")
    print(f"total time:   {total_time:.1f}s")
    print(f"saved:        {out_dir / 'best_weights.npy'}")
    print(f"history:      {out_dir / 'history.json'}")

    # Optional plot.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        gens = list(range(len(ga.history)))
        best = [h["best"] for h in ga.history]
        mean = [h["mean"] for h in ga.history]
        plt.figure(figsize=(8, 4.5))
        plt.plot(gens, best, label="best", linewidth=2)
        plt.plot(gens, mean, label="mean", linewidth=1.5, alpha=0.8)
        plt.xlabel("Generation")
        plt.ylabel("Fitness")
        plt.title("GA training — Flappy Bird")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path, dpi=120)
        print(f"plot:         {plot_path}")
    except Exception as e:
        print(f"(plot skipped: {e})")


if __name__ == "__main__":
    main()
