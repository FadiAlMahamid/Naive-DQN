import yaml
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import time

from environment import create_env

# Try to use a backend that works well for animation
try:
    matplotlib.use('TkAgg')
except Exception:
    pass


# ===================================================================
# --- Helper Function: load_config ---
# ===================================================================
def load_config(config_path="config.yaml"):
    """
    Loads configuration from a YAML file.

    Args:
        config_path (str): Path to the YAML configuration file.

    Returns:
        dict: The parsed configuration dictionary.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


# ===================================================================
# --- Helper Function: plot_results ---
# ===================================================================
def plot_results(episode_rewards, episode_losses, save_path, moving_avg_window=100):
    """
    Generates and saves a training progress plot showing rewards and losses.

    Args:
        episode_rewards (list): List of total rewards per episode.
        episode_losses (list): List of average losses per episode.
        save_path (str): The full path where the plot will be saved.
        moving_avg_window (int): The window size for calculating moving averages.
    """
    print(f"\nPlotting results to {save_path}...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # --- Plot 1: Rewards ---
    rewards = np.array(episode_rewards, dtype=np.float32)
    if len(rewards) >= moving_avg_window:
        moving_avg = np.convolve(rewards, np.ones(moving_avg_window) / moving_avg_window, mode='valid')
        ax1.plot(np.arange(moving_avg_window - 1, len(rewards)), moving_avg, label=f'Moving Avg ({moving_avg_window})')
    else:
        ax1.plot(rewards, alpha=0.5, label='Raw Rewards')

    ax1.set_title("Naive DQN: Training Rewards")
    ax1.set_ylabel("Total Reward")
    ax1.grid(True)
    ax1.legend()

    # --- Plot 2: Losses ---
    losses = np.array(episode_losses, dtype=np.float32)
    if len(losses) > 0:
        ax2.plot(losses, label='Episode Loss', alpha=0.3)

    ax2.set_title("Naive DQN: Training Loss")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Average Loss")
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    print("Plot saved successfully.")


# ===================================================================
# --- The Deployment / Visualization Function ---
# ===================================================================
def deploy(env_name, agent, num_trials=5, fps=30):
    """
    Visualizes a trained agent playing the environment using pure exploitation.

    Args:
        env_name (str): The name of the Atari environment.
        agent (DQNAgent): The trained DQN agent.
        num_trials (int): Number of episodes to play for visualization.
        fps (int): Frames per second for the visualization window.
    """
    print("\nDeploying Naive Agent (matplotlib)...")
    try:
        env, _, _ = create_env(env_name, render_mode="rgb_array")
    except Exception as e:
        print(f"Warning: Could not create rgb_array render env. {e}. Exiting deployment.")
        return

    plt.ion()
    fig, ax = plt.subplots()
    img = None

    # Breakout action names for logging
    ACTION_NAMES = {0: "NOOP", 1: "FIRE", 2: "RIGHT", 3: "LEFT"}

    for trial in range(num_trials):
        state, info = env.reset()
        terminal = False
        total_reward = 0.0
        action_counts = {}
        print(f"--- Trial {trial + 1} ---")
        time.sleep(1.0)

        while not terminal:
            # Pure exploitation: no epsilon exploration during deployment
            action = agent.choose_action(np.array(state), use_epsilon=False)
            action_counts[action] = action_counts.get(action, 0) + 1

            next_state, reward, done, truncated, _ = env.step(action)
            terminal = done or truncated
            state = next_state
            total_reward += reward

            frame = env.unwrapped.render()
            if img is None:
                img = ax.imshow(frame)
                ax.axis("off")
            else:
                img.set_data(frame)

            ax.set_title(f"Naive DQN | Trial {trial + 1} | Reward: {total_reward}")
            fig.canvas.draw()
            plt.pause(1.0 / fps)

            if not plt.fignum_exists(fig.number):
                print("Window closed by user.")
                env.close()
                return

        # Log action distribution for this trial
        total_actions = sum(action_counts.values())
        dist = ", ".join(
            f"{ACTION_NAMES.get(a, a)}: {c / total_actions * 100:.1f}%"
            for a, c in sorted(action_counts.items())
        )
        print(f"Trial {trial + 1} | Reward: {total_reward} | Actions: {{{dist}}}")

    env.close()
    plt.ioff()
    plt.close(fig)
