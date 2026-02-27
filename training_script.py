import torch
import numpy as np
import os

from dqn_agent import DQNAgent
from environment import create_env
from utils import load_config, plot_results, deploy


# ===================================================================
# --- The Training Function ---
# ===================================================================
def train(env, agent, num_episodes, start_episode, all_rewards, all_losses,
          print_every, moving_avg_window, target_reward,
          checkpoint_every, model_filepath, history_filepath):
    """
    Executes the main training loop using online learning (Naive DQN).

    Args:
        env (gym.Env): The preprocessed Atari environment.
        agent (DQNAgent): The Naive DQN agent.
        num_episodes (int): Total number of episodes to train for.
        start_episode (int): The episode index to start/resume from.
        all_rewards (list): List to store reward history.
        all_losses (list): List to store loss history.
        print_every (int): Frequency (in episodes) to log progress to console.
        moving_avg_window (int): Window size for reward logging.
        target_reward (float): Average reward threshold for early stopping.
        checkpoint_every (int): Frequency (in episodes) to save model checkpoints. 0 to disable.
        model_filepath (str): Path to save model weights.
        history_filepath (str): Path to save training history.

    Returns:
        tuple: (all_rewards, all_losses)
    """
    print(f"Starting NAIVE training (Online Learning) from episode {start_episode}...")

    for episode in range(start_episode, num_episodes):
        state, info = env.reset()
        total_reward = 0.0
        current_episode_losses = []
        terminal = False

        while not terminal:
            # 1. Choose action
            action = agent.choose_action(np.array(state))

            # 2. Step in the environment
            next_state, reward, done, truncated, info = env.step(action)
            terminal = done or truncated

            # 3. LEARN IMMEDIATELY (Naive Online Learning)
            # Update weights after every single step using the current transition.
            loss = agent.learn(np.array(state), action, reward, np.array(next_state), terminal)
            if loss is not None:
                current_episode_losses.append(loss)

            # 4. Move to next state
            state = next_state
            total_reward += reward

        all_rewards.append(total_reward)
        all_losses.append(np.mean(current_episode_losses) if current_episode_losses else 0.0)

        # Check for Early Stop based on moving average
        if len(all_rewards) >= moving_avg_window:
            avg_reward = np.mean(all_rewards[-moving_avg_window:])

            if (episode + 1) % print_every == 0:
                print(
                    f"Episode {episode + 1}/{num_episodes} | "
                    f"Steps: {agent.total_steps} | "
                    f"Frames: {agent.total_steps * 4} | "
                    f"Epsilon: {agent.epsilon:.4f} | "
                    f"Avg Reward (Last {moving_avg_window}): {avg_reward:.2f}"
                )

            if avg_reward >= target_reward:
                print(f"\nTarget reward of {target_reward} reached! Stopping training early.")
                break
        elif (episode + 1) % print_every == 0:
            print(f"Episode {episode + 1}/{num_episodes} | Steps: {agent.total_steps} | Frames: {agent.total_steps * 4} | Reward: {total_reward}")

        # Periodic checkpoint save
        if checkpoint_every > 0 and (episode + 1) % checkpoint_every == 0:
            print(f"  [Checkpoint] Saving model at episode {episode + 1}...")
            agent.save_model(model_filepath)
            np.savez(
                history_filepath,
                rewards=np.array(all_rewards, dtype=np.float32),
                losses=np.array(all_losses, dtype=np.float32),
                total_steps=np.array(agent.total_steps, dtype=np.int64)
            )

    print("Training finished.")
    return all_rewards, all_losses


# ===================================================================
# --- Main Execution ---
# ===================================================================
def main():
    """
    Entry point for the Naive DQN training and evaluation script.
    """
    print("--- Starting Naive DQN Breakout ---")

    # --- 1. Load Configuration ---
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    cfg = load_config(os.path.join(SCRIPT_DIR, "config.yaml"))

    # --- 2. Set Seed for Reproducibility ---
    seed = cfg["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)

    # --- 3. Set Device ---
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # --- 4. Save Location Setup ---
    results_dir = os.path.join(SCRIPT_DIR, cfg["paths"]["results_dir"])
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    model_filepath = os.path.join(results_dir, cfg["paths"]["model_filename"])
    history_filepath = os.path.join(results_dir, cfg["paths"]["history_filename"])
    plot_filepath = os.path.join(results_dir, cfg["paths"]["plot_filename"])

    # --- 5. Initialization ---
    env_name = cfg["environment"]["name"]
    env, state_shape, action_size = create_env(env_name)

    agent_cfg = cfg["agent"]
    agent = DQNAgent(
        state_shape=state_shape,
        action_size=action_size,
        learning_rate=agent_cfg["learning_rate"],
        gamma=agent_cfg["gamma"],
        epsilon_start=agent_cfg["epsilon_start"],
        epsilon_min=agent_cfg["epsilon_min"],
        epsilon_decay_steps=agent_cfg["epsilon_decay_steps"],
        device=device,
        loss_function=agent_cfg["loss_function"],
        optimizer=agent_cfg["optimizer"],
        grad_clip_norm=agent_cfg.get("grad_clip_norm", 1.0),
        clip_rewards=agent_cfg.get("clip_rewards", True)
    )

    # --- 6. Mode Selection ---
    # 'new'    -> train from scratch
    # 'resume' -> load model + history and continue training
    # 'deploy' -> just watch the trained agent play
    train_cfg = cfg["training"]
    mode = train_cfg["mode"]

    episode_rewards = []
    episode_losses = []
    start_episode = 0

    # If resuming or deploying, load model and history
    if mode in ['resume', 'deploy']:
        if os.path.exists(model_filepath):
            print(f"Loading model from {model_filepath}...")
            agent.load_model(model_filepath)

            if os.path.exists(history_filepath):
                print(f"Loading history from {history_filepath}...")
                data = np.load(history_filepath)
                episode_rewards = data['rewards'].tolist()
                episode_losses = data['losses'].tolist()
                start_episode = len(episode_rewards)

                if 'total_steps' in data:
                    agent.total_steps = int(data['total_steps'])
                else:
                    agent.total_steps = start_episode * 200  # fallback estimate

                # Update epsilon based on current step count
                if hasattr(agent, "update_epsilon"):
                    agent.update_epsilon()
                print(f"Resuming from Episode {start_episode}, Step {agent.total_steps}")
            else:
                print("Warning: Model found but no history file.")
        else:
            print(f"No model found at {model_filepath}. Starting from scratch.")
            mode = 'new'

    # --- 7. Training ---
    if mode in ['new', 'resume']:
        try:
            episode_rewards, episode_losses = train(
                env=env,
                agent=agent,
                num_episodes=train_cfg["num_episodes"],
                start_episode=start_episode,
                all_rewards=episode_rewards,
                all_losses=episode_losses,
                print_every=train_cfg["print_every"],
                moving_avg_window=train_cfg["plot_window"],
                target_reward=train_cfg["target_reward"],
                checkpoint_every=train_cfg.get("checkpoint_every", 0),
                model_filepath=model_filepath,
                history_filepath=history_filepath
            )
        except KeyboardInterrupt:
            print("\nTraining interrupted by user.")
        finally:
            print(f"Saving model and history to {results_dir}...")
            agent.save_model(model_filepath)
            np.savez(
                history_filepath,
                rewards=np.array(episode_rewards, dtype=np.float32),
                losses=np.array(episode_losses, dtype=np.float32),
                total_steps=np.array(agent.total_steps, dtype=np.int64)
            )
            plot_results(episode_rewards, episode_losses, save_path=plot_filepath, moving_avg_window=train_cfg["plot_window"])

    # --- 8. Deployment ---
    if mode == 'deploy':
        deploy(env_name, agent)

    env.close()
    print("\n--- Program Finished ---")

if __name__ == "__main__":
    main()
