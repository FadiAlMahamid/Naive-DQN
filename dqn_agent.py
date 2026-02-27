import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from q_network import QNetwork

# ===================================================================
# --- The Naive DQN Agent Class ---
# ===================================================================
class DQNAgent:
    """
    The Naive DQN agent.
    It learns online from single samples (no Replay Buffer)
    and uses the same network for targets (no Target Network).
    """
    def __init__(self, state_shape, action_size, learning_rate, gamma,
                 epsilon_start, epsilon_min, epsilon_decay_steps, device,
                 loss_function="huber", optimizer="adam",
                 grad_clip_norm=1.0, clip_rewards=True):
        """
        Initializes the Naive DQNAgent.
        """
        self.state_shape = state_shape
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay_steps = epsilon_decay_steps
        self.epsilon_start = epsilon_start
        self.device = device
        self.grad_clip_norm = grad_clip_norm
        self.clip_rewards = clip_rewards

        # Total steps taken across all training episodes (used for epsilon decay)
        self.total_steps = 0

        # Initialize the Q-Network.
        # In this Naive version, we only have ONE network.
        self.policy_network = QNetwork(state_shape, action_size).to(self.device)

        # Set up the optimizer to update the network weights
        if optimizer == "rmsprop":
            self.optimizer = optim.RMSprop(self.policy_network.parameters(), lr=learning_rate)
        else:
            self.optimizer = optim.Adam(self.policy_network.parameters(), lr=learning_rate)

        # Set up the loss function.
        if loss_function == "huber":
            self.loss_fn = nn.SmoothL1Loss()
        else:
            self.loss_fn = nn.MSELoss()

    def choose_action(self, state, use_epsilon=True):
        """
        Chooses an action using the epsilon-greedy policy.
        """
        if use_epsilon:
            self.update_epsilon()
            self.total_steps += 1

        # Epsilon-greedy logic
        if use_epsilon and np.random.rand() < self.epsilon:
            # EXPLORE: Choose a random action
            return np.random.randint(self.action_size)
        else:
            # EXPLOIT: Choose the best action from the Q-network
            with torch.no_grad():
                # Convert state to a tensor, add batch dim, send to device
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)

                # Get Q-values from the network
                q_values = self.policy_network(state_tensor)

                # Return the index of the highest Q-value
                return q_values.argmax().item()

    def learn(self, state, action, reward, next_state, done):
        """
        Performs a single gradient descent step using only the current transition.
        This is the "Naive" way: No Replay Buffer, No Target Network.
        """
        # Clip reward if enabled
        if self.clip_rewards:
            reward = np.clip(reward, -1.0, 1.0)

        # 1. Convert the single transition to tensors and add batch dimension [1, ...]
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        next_state_t = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0).to(self.device)
        reward_t = torch.tensor([reward], dtype=torch.float32).unsqueeze(0).to(self.device)
        done_t = torch.tensor([float(done)], dtype=torch.float32).unsqueeze(0).to(self.device)
        action_t = torch.tensor([action], dtype=torch.int64).unsqueeze(0).to(self.device)

        # 2. Calculate Q(s, a) - The "Prediction"
        # Get Q-values for the current state and select the taken action
        q_prediction = self.policy_network(state_t).gather(1, action_t)

        # 3. Calculate the TD Target - The "Correct Answer"
        # In Naive DQN, we use the SAME network to estimate the value of the next state.
        # This creates the "Moving Target" problem.
        with torch.no_grad():
            q_next_max = self.policy_network(next_state_t).max(1)[0].unsqueeze(1)
            # Bellman Equation: R + gamma * max Q(s', a')
            q_target = reward_t + (1 - done_t) * self.gamma * q_next_max

        # 4. Calculate the Loss
        loss = self.loss_fn(q_prediction, q_target)

        # 5. Perform Gradient Descent
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), self.grad_clip_norm)
        self.optimizer.step()

        return loss.item()

    def update_epsilon(self):
        """
        Performs linear decay on the epsilon value.
        """
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon_start - (self.total_steps * (self.epsilon_start - self.epsilon_min) / self.epsilon_decay_steps)
        )

    def save_model(self, filepath):
        """Saves weights to file."""
        torch.save(self.policy_network.state_dict(), filepath)

    def load_model(self, filepath):
        """Loads weights from file."""
        self.policy_network.load_state_dict(torch.load(filepath, map_location=self.device))
        self.policy_network.eval()
