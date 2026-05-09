# Flappy Bird — Neural Network + Genetic Algorithm

A neural-network agent that learns to play Flappy Bird through a Genetic
Algorithm (no gradients, no reinforcement learning). Implemented from
scratch in Python with `pygame` and `numpy`.

The full technical write-up is in [`report/REPORT.md`](report/REPORT.md).

## Project layout

```
project/
├── game/                 # Flappy Bird environment (visual + headless)
├── neural_network/       # feed-forward NN parameterised by a flat vector
├── ga_or_pso/            # Genetic Algorithm
├── train.py              # GA training loop
├── evaluate.py           # play with trained weights / benchmark
├── requirements.txt
└── report/
    ├── REPORT.md
    ├── fitness.png       # fitness vs generation
    ├── history.json      # raw training metrics + hyperparameters
    └── best_weights.npy  # best individual after training
```

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.12, pygame 2.6, numpy, matplotlib.

## Train

```bash
# Fast smoke run (~10 s)
python train.py --generations 25 --population 40 --episodes 2 --max-frames 4000

# Full reported run (~5 min, CPU)
python train.py --generations 50 --population 60 --episodes 4 --max-frames 6000
```

Useful flags:

| Flag                | Default | Meaning                                  |
| ------------------- | ------- | ---------------------------------------- |
| `--generations`     | 40      | number of GA generations                 |
| `--population`      | 50      | individuals per generation               |
| `--episodes`        | 3       | games per individual (averaged)          |
| `--max-frames`      | 3000    | cap per episode                          |
| `--hidden`          | 8       | hidden-layer size                        |
| `--mutation-rate`   | 0.08    | per-gene mutation probability            |
| `--mutation-sigma`  | 0.4     | mutation noise std                       |
| `--crossover-rate`  | 0.8     | probability a pair undergoes crossover   |
| `--elitism`         | 4       | top-k copied to next generation          |
| `--target-fitness`  | None    | early-stop threshold                     |
| `--seed`            | 42      | reproducibility                          |

Training on a headless Windows machine:

```bash
FLAPPY_HEADLESS=1 python train.py
```

Training writes:

- `report/best_weights.npy` — best individual so far (saved each generation)
- `report/history.json` — generation-by-generation best/mean/median/worst
- `report/fitness.png` — fitness curve plot

## Evaluate / play

```bash
# Watch the trained agent play (pygame window)
python evaluate.py

# Benchmark on N fresh random seeds without rendering
python evaluate.py --no-render --episodes 5 --seed 100
```

## Recording a demo GIF

The simplest path is to record the pygame window with an external screen
recorder (e.g. ScreenToGif / OBS). For a frame-accurate capture:

```bash
python evaluate.py --episodes 1 --seed 100
```

## Reproducing the reported run

```bash
FLAPPY_HEADLESS=1 python train.py \
    --generations 50 --population 60 \
    --episodes 4 --max-frames 6000 \
    --target-fitness 2000 --seed 11

python evaluate.py --no-render --episodes 5 --seed 100 --max-frames 30000
```

Expected: best fitness saturates near 1040 around generation ~25–30; the
benchmark reports a mean score of ~80–100 pipes per episode and a max of
130+.
