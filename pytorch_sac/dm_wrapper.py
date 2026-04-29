import numpy as np
from dm_control import suite
class DMControlWrapper:
    def __init__(self, reward_type="dense", seed=0):
        self.env = suite.load("reacher", "easy")
        self.reward_type = reward_type
        self.seed = seed

        self._max_episode_steps = 1000

        # Initialize once to get observation shape
        ts = self.env.reset()
        self.timestep = ts

        # action spec
        self.action_spec = self.env.action_spec()
        self.action_space = self.action_spec.shape

        # observation shape
        self.observation_space = self._get_obs().shape

    def reset(self):
        self.timestep = self.env.reset()
        self.steps = 0
        return self._get_obs()

    def step(self, action):
        action = action.astype(np.float32)  # important for mujoco

        ts = self.env.step(action)
        self.timestep = ts
        self.steps += 1

        obs = self._get_obs()
        reward = self._compute_reward(action)

        done = ts.last() or self.steps >= self._max_episode_steps

        return obs, reward, done, {}

    def _get_obs(self):
        obs = []
        for v in self.timestep.observation.values():
            obs.append(v.ravel())
        return np.concatenate(obs, axis=0)

    def _compute_reward(self, action):
        obs = self.timestep.observation

        to_target = obs["to_target"]
        dist = np.linalg.norm(to_target)

        if self.reward_type == "dense":  # R_a
            if dist < 0.05:
                return 1.0
            return -dist - np.sum(action ** 2)

        elif self.reward_type == "sparse":  # R_b
            return 1.0 if dist < 0.05 else 0.0

        elif self.reward_type == "step_penalty":  # R_c
            return -1.0

        else:
            raise ValueError("Invalid reward_type")

    def sample_action(self):
        return np.random.uniform(
            self.action_spec.minimum,
            self.action_spec.maximum
        ).astype(np.float32)