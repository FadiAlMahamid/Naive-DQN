import gymnasium as gym
import ale_py  # Atari backend
gym.register_envs(ale_py)


# ===================================================================
# --- FireResetEnv wrapper ---
# ===================================================================
class FireResetEnv(gym.Wrapper):
    """
    Wrapper that automatically takes a FIRE action after reset.
    Ensures the ball is launched so the agent can begin acting.
    """
    def __init__(self, env):
        """
        Initializes the FireResetEnv wrapper.

        Args:
            env (gym.Env): The original Gymnasium environment.
        """
        super().__init__(env)
        meanings = env.unwrapped.get_action_meanings()
        self.fire_action = meanings.index("FIRE")

    def reset(self, **kwargs):
        """
        Resets the environment and immediately takes a FIRE action.

        Args:
            **kwargs: Arbitrary keyword arguments for the environment reset.

        Returns:
            tuple: A tuple containing the initial observation and info dictionary.
        """
        obs, info = self.env.reset(**kwargs)
        # Press FIRE once to launch the ball
        obs, reward, terminated, truncated, info = self.env.step(self.fire_action)
        if terminated or truncated:
            # Extremely rare, but just in case: reset again
            obs, info = self.env.reset(**kwargs)
        return obs, info


# ===================================================================
# --- Helper Function: create_env ---
# ===================================================================
def create_env(env_name, render_mode=None):
    """
    Creates the Atari environment with standard preprocessing and frame stacking.

    Args:
        env_name (str): The name of the Atari environment.
        render_mode (str, optional): The mode for rendering. Defaults to None.

    Returns:
        tuple: (env, state_shape, action_size)
    """
    env = gym.make(env_name, render_mode=render_mode, frameskip=1)

    # AtariPreprocessing MUST wrap the base env first so that its no-op reset
    # (1-30 random NOOPs) happens BEFORE the ball is launched.
    # If FireResetEnv were inside AtariPreprocessing, the ball would launch first,
    # then drift uncontrolled during the no-op steps.
    env = gym.wrappers.AtariPreprocessing(
        env,
        frame_skip=4,
        screen_size=84,
        grayscale_obs=True,
        terminal_on_life_loss=True
    )

    # FireResetEnv wraps AFTER preprocessing so FIRE happens after no-op reset.
    # This ensures the ball launches right when the agent gets control.
    env = FireResetEnv(env)

    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    return env, env.observation_space.shape, env.action_space.n
