# Naive DQN: Atari Breakout

A deliberate **Naive Deep Q-Network** implementation applied to `BreakoutNoFrameskip-v4` from OpenAI Gymnasium. This project demonstrates the fundamental limitations of online DQN learning — training **without a Replay Buffer** and **without a Target Network** — to motivate why these two components were critical innovations in the original [DeepMind DQN paper (2015)](https://www.nature.com/articles/nature14236).

## Project Overview

The agent attempts to learn Atari Breakout using a convolutional neural network to approximate Q-values, but updates its weights **online from single transitions** (no experience replay) and uses the **same network for both prediction and target computation** (no target network). This intentionally exposes two core instability problems:

1. **Catastrophic Forgetting** — Without a replay buffer, the agent only learns from the current transition. Sequential, correlated samples cause it to overwrite previously learned behavior.
2. **Moving Target Problem** — Without a separate target network, the Q-value targets shift with every gradient step, preventing stable convergence.

### Core Features

- **Modular Architecture:** Separated into distinct files for the environment, agent, network, utilities, and training logic.
- **YAML Configuration:** All hyperparameters, paths, and execution modes are controlled via `config.yaml` — no need to edit code between experiments.
- **GPU/MPS Support:** Automatic device detection for CUDA, Apple Silicon (MPS), or CPU fallback.
- **Persistent Storage:**
  - `.pth` files store the trained model weights.
  - `.npz` files store the full training history (rewards, losses, step count).
- **Visualization:** Automatic generation of reward and loss training curves, plus a deployment mode with action distribution logging to diagnose policy collapse.

---

## Project Structure

```
Naive DQN/
├── config.yaml            # All hyperparameters and settings
├── q_network.py           # CNN architecture (DeepMind 2015 style)
├── dqn_agent.py           # Naive DQN agent (online learning, no target network)
├── environment.py         # Gym environment setup with Atari preprocessing
├── utils.py               # Config loading, plotting, and deployment visualization
├── training_script.py     # Training loop and main entry point
└── naive_dqn_results/     # Generated outputs (model, history, plots)
```

---

## Expected Results

The Naive DQN **fails to learn a stable or competent policy** on Breakout. While the agent picks up marginal improvement over 10,000 episodes, it never reaches anything close to human-level or standard DQN performance (which achieves 30–400+ average reward).

### Training Rewards

The reward plot shows a slow, noisy climb from ~0.3 to a peak of ~2.6 around episode 7,500 — meaning the agent occasionally breaks 1–2 bricks. However, performance then **drops back to ~1.0** by episode 10,000, demonstrating **catastrophic forgetting**: without a replay buffer, the agent overwrites previously learned behavior as it trains on new correlated sequences.

![Training Plot](naive_dqn_results/training_plots.png)

### Training Loss

The loss plot reveals extreme instability early in training (spikes up to 11) caused by the **moving target problem** — the same network is used for both prediction and target computation, so Q-value targets shift with every gradient step. Loss eventually collapses to near zero, not because the agent converged, but because Q-values saturate and gradients vanish.

### Key Observations

- **Marginal learning, not real competence:** A moving average reward of ~1.5 means the agent breaks 1–2 bricks per game on average — far from a useful policy.
- **Instability and regression:** The sharp drop after episode 7,500 shows the agent losing what little it learned, a hallmark of training without experience replay.
- **Loss collapse ≠ convergence:** Near-zero loss after episode 2,000 is misleading — it reflects Q-value saturation rather than accurate value estimation.

These results directly demonstrate **why the Replay Buffer and Target Network were necessary** innovations in the original DQN paper.

---

## Getting Started

### Prerequisites

- Python 3.10+
- PyTorch
- Gymnasium with Atari support (`ale-py`)
- NumPy, Matplotlib, PyYAML

### Installation

```bash
pip install torch gymnasium ale-py numpy matplotlib pyyaml
```

### Running the Script

Control the execution mode via `config.yaml`:

```yaml
training:
  mode: "new"      # Train from scratch
  # mode: "resume" # Load saved model and continue training
  # mode: "deploy" # Watch the trained agent play
```

Then run:

```bash
python training_script.py
```

---

## Configuration

All parameters are managed in [`config.yaml`](config.yaml):

| Parameter | Default | Description |
|---|---|---|
| `num_episodes` | 10000 | Total training episodes |
| `target_reward` | 400 | Early stopping threshold (unreachable for Naive DQN) |
| `optimizer` | adam | Optimizer type (`adam` or `rmsprop`) |
| `learning_rate` | 0.0001 | Optimizer learning rate |
| `gamma` | 0.99 | Discount factor |
| `epsilon_start` | 1.0 | Initial exploration rate |
| `epsilon_min` | 0.01 | Minimum exploration rate |
| `epsilon_decay_steps` | 200000 | Steps for linear epsilon decay |
| `loss_function` | huber | Loss type (`huber` or `mse`) |
| `seed` | 42 | Random seed for reproducibility |

---

## Why This Fails (By Design)

| Problem | Cause | What You See |
|---|---|---|
| **Catastrophic Forgetting** | No replay buffer; agent trains on correlated sequential samples | Reward climbs to ~2.6 then regresses to ~1.0 — learned behavior is overwritten |
| **Moving Target** | Same network used for prediction and target; targets shift every step | Loss spikes to 11 early on, then collapses to near zero (Q-value saturation) |
| **No Real Convergence** | Combined instability prevents stable policy learning | Average reward stays at 1–2 bricks per game after 10,000 episodes (vs. 30–400+ for standard DQN) |

The solution to all three problems is the standard DQN architecture: **Experience Replay Buffer** + **Target Network**, as introduced by Mnih et al. (2015).
