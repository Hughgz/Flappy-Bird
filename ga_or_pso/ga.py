"""Genetic Algorithm for evolving the neural-network policy.

Encoding: each individual is a flat numpy vector of weights+biases for the
NN. Population is a (pop_size, num_params) numpy array.

Operators:
- Selection: tournament selection (size = tournament_size)
- Crossover: uniform crossover (per-gene 50/50 mix between two parents)
- Mutation: gaussian noise added to each gene with probability mutation_rate
- Elitism: top-k best individuals copied to the next generation unchanged
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np


@dataclass
class GAConfig:
    population_size: int = 50
    num_params: int = 0           # filled in by user (NN.num_params)
    elitism: int = 4
    tournament_size: int = 4
    crossover_rate: float = 0.8
    mutation_rate: float = 0.05
    mutation_sigma: float = 0.4
    init_sigma: float = 1.0
    seed: Optional[int] = None


@dataclass
class GeneticAlgorithm:
    config: GAConfig
    fitness_fn: Callable[[np.ndarray], float] = field(default=lambda x: 0.0)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.config.seed)
        self.population = self.rng.normal(
            0.0, self.config.init_sigma,
            size=(self.config.population_size, self.config.num_params),
        )
        self.fitness: np.ndarray = np.zeros(self.config.population_size)
        self.history: List[dict] = []
        self.best_individual: Optional[np.ndarray] = None
        self.best_fitness: float = -np.inf

    # ------------------------------------------------------------ evaluation
    def evaluate(self) -> None:
        for i in range(self.config.population_size):
            self.fitness[i] = self.fitness_fn(self.population[i])
        idx = int(np.argmax(self.fitness))
        if self.fitness[idx] > self.best_fitness:
            self.best_fitness = float(self.fitness[idx])
            self.best_individual = self.population[idx].copy()

    # ------------------------------------------------------------- operators
    def _tournament(self) -> np.ndarray:
        idx = self.rng.integers(0, self.config.population_size,
                                size=self.config.tournament_size)
        winner = idx[int(np.argmax(self.fitness[idx]))]
        return self.population[winner]

    def _crossover(self, p1: np.ndarray, p2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.rng.random() > self.config.crossover_rate:
            return p1.copy(), p2.copy()
        mask = self.rng.random(self.config.num_params) < 0.5
        c1 = np.where(mask, p1, p2)
        c2 = np.where(mask, p2, p1)
        return c1, c2

    def _mutate(self, child: np.ndarray) -> np.ndarray:
        mask = self.rng.random(self.config.num_params) < self.config.mutation_rate
        noise = self.rng.normal(0.0, self.config.mutation_sigma,
                                size=self.config.num_params)
        return child + mask * noise

    # ---------------------------------------------------------------- step
    def step(self) -> dict:
        """Run one generation. Assumes self.evaluate() has been called."""
        cfg = self.config
        order = np.argsort(-self.fitness)  # descending
        new_pop = np.empty_like(self.population)
        # Elitism.
        for k in range(cfg.elitism):
            new_pop[k] = self.population[order[k]].copy()
        # Fill rest with offspring.
        i = cfg.elitism
        while i < cfg.population_size:
            p1 = self._tournament()
            p2 = self._tournament()
            c1, c2 = self._crossover(p1, p2)
            c1 = self._mutate(c1)
            c2 = self._mutate(c2)
            new_pop[i] = c1
            i += 1
            if i < cfg.population_size:
                new_pop[i] = c2
                i += 1
        self.population = new_pop

        record = {
            "best": float(self.fitness.max()),
            "mean": float(self.fitness.mean()),
            "median": float(np.median(self.fitness)),
            "worst": float(self.fitness.min()),
        }
        self.history.append(record)
        return record
