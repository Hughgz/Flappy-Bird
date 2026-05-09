# Training a Flappy Bird Agent with a Neural Network and a Genetic Algorithm

## 1. Overview

This project trains a feed-forward neural network to play Flappy Bird
autonomously. The network's weights are evolved by a Genetic Algorithm (GA),
i.e. there is no gradient-based learning — the bird improves only through
selection, crossover and mutation across generations.

The implementation is split into three modules:

```
project/
├── game/                 # Flappy Bird environment (visual + headless)
├── neural_network/       # tiny feed-forward NN parameterised by a flat vector
├── ga_or_pso/            # Genetic Algorithm operating on those vectors
├── train.py              # GA training loop with logging and plots
├── evaluate.py           # load best weights and play (visual or benchmark)
├── requirements.txt
└── report/
    ├── REPORT.md         # this document
    ├── fitness.png       # fitness vs generation
    ├── history.json      # raw training metrics + hyperparameters
    └── best_weights.npy  # best individual at end of training
```

## 2. Game Environment

The environment lives in `game/flappy.py` and is a clean reimplementation of
the Flappy Bird mechanics — geometric shapes (circle for the bird, rectangles
for the pipes) so it runs without sprite assets.

Key parameters (`GameConfig`):

| Parameter         | Value | Notes                                    |
| ----------------- | ----- | ---------------------------------------- |
| `width`/`height`  | 400/600 | window dimensions in pixels            |
| `gravity`         | 0.5   | applied each frame                       |
| `flap_velocity`   | -8.0  | y-velocity set when the agent flaps      |
| `max_fall_speed`  | 12.0  | terminal velocity (clamps gravity)       |
| `pipe_gap`        | 150   | vertical gap each pipe presents          |
| `pipe_speed`      | 3.0   | pipes drift left this many px per frame  |
| `pipe_spacing`    | 200   | horizontal distance between pipes        |
| `bird_x`          | 80    | bird is fixed on the x-axis              |
| `bird_radius`     | 14    | used for collision                       |

The agent has two actions:

- **0** — do nothing
- **1** — flap (sets vertical velocity to `flap_velocity`)

`step(action)` advances one frame and returns `(state, reward, done)`. The
environment supports a **headless** mode (`render=False`) for fast GA
evaluation and a **visual** pygame mode (`render=True`) for demos.

## 3. Neural Network Design

### 3.1 Inputs (5 features)

All inputs are normalised so each is in roughly `[-1, 1]`.

| # | Feature                                | Definition                                      |
| - | -------------------------------------- | ----------------------------------------------- |
| 1 | bird vertical position                 | `bird_y / height`                               |
| 2 | bird vertical velocity                 | `bird_vy / max_fall_speed`                      |
| 3 | horizontal distance to next pipe       | `(pipe.x + pipe_width − bird_x) / width`        |
| 4 | signed gap from bird to top of gap     | `(bird_y − gap_top) / height`                   |
| 5 | signed gap from bottom of gap to bird  | `(gap_bottom − bird_y) / height`                |

Features 4 and 5 together encode *where in the gap* the bird is — a single
"distance to gap centre" feature is ambiguous (above or below?), so two
signed distances are used instead. Feature 3 tells the agent how soon it
must commit; features 1 and 2 give it self-awareness of its state.

### 3.2 Output

A single neuron in `[0, 1]` (sigmoid). The action is `1` (flap) when the
output exceeds `0.5`, and `0` otherwise. A single-neuron output keeps the
parameter count low and matches the binary action space.

### 3.3 Architecture

```
Input(5)  →  Dense(8, tanh)  →  Dense(1, sigmoid)
```

- 1 hidden layer with 8 units (tanh activation)
- output layer with 1 unit (sigmoid activation)
- total parameters: **57** (= 5·8 + 8 + 8·1 + 1)

`tanh` was chosen for the hidden layer because all input features are
bounded and signed; `tanh` keeps activations in `[-1, 1]` and behaves well
with the small Gaussian-initialised weights used by the GA.

### 3.4 Weight representation

The network stores weights and biases in a single flat numpy vector
(`NeuralNetwork.get_params()` / `set_params()`). The GA therefore treats an
individual as a 57-dimensional real-valued chromosome — the standard
encoding for evolving small NN policies (a "neuro-evolution" parameter
vector).

## 4. Genetic Algorithm

Implemented in `ga_or_pso/ga.py`. Operating on real-valued vectors of length
`num_params`.

### 4.1 Individual / population

- An **individual** is a numpy array of shape `(num_params,)`.
- The **population** is a numpy array of shape `(pop_size, num_params)`.
- **Initialisation**: `N(0, init_sigma²)` — i.e. small Gaussian random
  weights, the standard initial distribution for tiny MLPs.

### 4.2 Selection

**Tournament selection** (size = 4). To pick a parent, sample `k` random
individuals and return the fittest. This is preferred over fitness-
proportional selection because it is robust to fitness scaling — Flappy
Bird fitness can vary by orders of magnitude during training (a few-frame
death versus a long survival), and tournament selection only cares about
the relative ordering inside each tournament.

### 4.3 Crossover

**Uniform crossover**, applied with probability `crossover_rate = 0.8`.
Each gene of the child is taken independently from parent 1 or parent 2 with
probability 0.5. Two children are produced per crossover (one with the
mask, one with its complement) so the population fills evenly.

Uniform crossover is well-suited to NN weight vectors because there is no
locality structure — neighbouring weights are not more related than distant
ones, so single-point or k-point crossover would offer no advantage.

### 4.4 Mutation

**Per-gene Gaussian mutation**: with probability `mutation_rate = 0.08`,
each gene receives additive noise drawn from `N(0, mutation_sigma²)` with
`mutation_sigma = 0.4`. A relatively high mutation sigma keeps the search
exploratory; a low rate avoids destroying the structure that elitism
preserves.

### 4.5 Elitism

The top **4 individuals** of each generation are copied unchanged to the
next generation. This guarantees the best fitness is monotonically non-
decreasing across generations and protects strong solutions from being lost
to bad crossovers or mutations.

### 4.6 Hyperparameters used in the reported run

| Parameter         | Value |
| ----------------- | ----- |
| population size   | 60    |
| generations       | 50    |
| episodes / eval   | 4 (averaged) |
| max frames / eval | 6 000 |
| elitism           | 4     |
| tournament size   | 4     |
| crossover rate    | 0.8   |
| mutation rate     | 0.08  |
| mutation sigma    | 0.4   |
| init sigma        | 1.0   |
| RNG seed          | 11    |

## 5. Fitness Function

Fitness is the **per-frame reward sum** of an episode, averaged over several
random episodes per evaluation:

```
reward(t) = +0.1                       (every frame the bird is still alive)
          + 5.0    if a pipe was passed at frame t
          − 1.0    if the bird died at frame t   (terminal)
```

So `fitness(individual) = mean over k episodes of  Σ reward(t)`.

### Why this design

- **+0.1 / frame (survival)** gives a *dense* signal early in training when
  the agent cannot pass any pipes yet. Without it, almost every random
  individual would have fitness 0 and the GA would be unable to discriminate
  between "dies in 5 frames" and "dies in 200 frames", which kills early
  selection pressure.
- **+5.0 / pipe (objective)** is the actual goal. Once individuals can
  survive a few seconds, this term dominates and pushes the population
  towards passing pipes rather than just floating idly.
- **-1.0 on death** discourages risky behaviour at the margins. It is small
  compared to the +5 pipe bonus so the agent is not punished for dying
  *after* a long run, but it still nudges the agent to choose strategies
  that survive over strategies that crash quickly.
- **Multi-episode averaging** (`episodes=4`) reduces fitness noise from the
  random pipe layout. A single episode is too noisy — a strong policy that
  happens to start with a bad gap may score worse than a weak policy with
  an easy start, and selection then rewards luck rather than skill. Each
  fitness evaluation also draws *fresh* random seeds so the GA cannot
  overfit to a fixed pipe sequence.

## 6. Experiments and Evaluation

### 6.1 Configuration

- **OS**: Windows 11
- **Python**: 3.12
- **Libraries**: pygame 2.6, numpy, matplotlib
- **Hardware**: laptop CPU (single-threaded, no GPU; the work is dominated
  by the game-step loop, not the NN forward pass).

### 6.2 Training time and convergence

A run of **50 generations × 60 individuals × 4 episodes** completed in
about **280 seconds** (≈4.7 minutes) on the test machine. Notable
checkpoints from the run (best fitness):

| Generation | Best fitness | Notes                          |
| ----------:| -----------: | ------------------------------ |
| 0          | 12.6         | random NN — barely survives    |
| 10         | 51.2         | learns a basic flap rhythm     |
| 20         | 100.7        | clears a few pipes consistently|
| 21         | 567.9        | qualitative jump — found gap-centring strategy |
| 25         | 1 040.0      | saturates the per-episode fitness cap |
| 50 (final) | 1 040.0      | still saturated                |

The dramatic jump at generation 21 is typical of neuro-evolution: a single
mutation flips the bird from "always dies" to "always centres in the gap",
and elitism then preserves it.

`fitness.png` (alongside this report) plots best and mean fitness per
generation.

### 6.3 Best agent performance

Benchmarked on **5 unseen random seeds** with `max_frames = 30 000`:

| Episode | Pipes passed | Frames survived |
| ------: | -----------: | --------------: |
| 1       | 109          |  7 402          |
| 2       |  93          |  6 336          |
| 3       |  42          |  2 898          |
| 4       | 137          |  9 269          |
| 5       |  55          |  3 762          |
| **mean**| **87.2**     | **5 933.4**     |
| **max** | **137**      |  9 269          |

The agent reliably clears tens of pipes on every seed, which is well above
human casual scores and demonstrates that the GA found a generalising
policy rather than memorising a single map.

## 7. Discussion

### 7.1 Strengths

- **Tiny model, no gradients**: 57 parameters and pure CPU. The GA is
  embarrassingly parallel-friendly and would scale linearly if multiprocessed.
- **Stable training**: elitism + multi-episode fitness produces a
  monotonically non-decreasing best curve and avoids fitness-noise
  regression.
- **Game-state inputs** (5 features) work very well for Flappy Bird because
  the optimal policy is essentially a 2-D function of "where am I in the
  gap?" and "how fast am I moving?". A larger input or a CNN would be
  unnecessary.

### 7.2 Limitations and challenges

- **Fitness saturation**: with `max_frames = 6 000` the fitness cap is
  ~`0.1·6000 + 5·N ≈ 600 + 5N`. The best policy hits this cap in many
  episodes, so post-saturation generations cannot select between "good"
  and "even better" policies. Raising `max_frames` (or making the fitness
  unbounded by capping only on death) would resolve this.
- **Variance across seeds**: the agent's score on fresh seeds (42 to 137
  pipes) shows it is competent everywhere but not optimal everywhere. More
  episodes per evaluation would reduce this variance at the cost of
  training time.
- **Local optima early on**: random initialisation often produces
  populations that all "fly into the ceiling" or "do nothing"; many seeds
  spend ~20 generations stuck at fitness ~50 before the first successful
  mutation. Larger populations or seeded initial weights would shorten
  this phase.
- **Hyperparameter sensitivity**: the GA is sensitive to `mutation_sigma`
  and `mutation_rate`; values too small leave the population stuck, too
  large destroy good solutions.

### 7.3 Possible improvements

- **PSO** as an alternative: each particle would store position
  (= weight vector), velocity, personal best, and use the swarm best.
  Likely faster early convergence on a smooth landscape like this one.
- **NEAT** would evolve topology in addition to weights, removing the
  need to choose hidden-layer size by hand.
- **CNN / vision-based input**: use raw pixels instead of state features —
  more general but much slower per individual; the GA would have to evolve
  thousands of conv-layer weights.
- **Hybrid GA + gradient descent**: train the GA-evolved weights further
  with reinforcement learning (e.g. policy gradients) using the GA solution
  as a warm start. This often beats either method alone.
- **Reinforcement learning** (DQN, PPO) directly: trades the simplicity of
  GA for sample efficiency and a smoother learning signal.

## 8. Conclusion

A 57-parameter feed-forward neural network, trained with a textbook
Genetic Algorithm (tournament selection + uniform crossover + Gaussian
mutation + elitism), is sufficient to play Flappy Bird at a level far above
casual human play. The whole pipeline trains in under 5 minutes on a CPU,
shows the characteristic "flat then sudden jump" learning curve of
neuro-evolution, and produces a policy that generalises across unseen
random pipe layouts — confirming that the choice of input features and
fitness function (rather than network depth or fancy training) is the
dominant design decision for this problem.
