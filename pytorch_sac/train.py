#!/usr/bin/env python3
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import math
import os
import sys
import time
import pickle as pkl

from video import VideoRecorder
from logger import Logger
from replay_buffer import ReplayBuffer
import utils

# import dmc2gym
import hydra
from dm_control import suite
import numpy as np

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

        fingertip = obs["fingertip"]
        target = obs["target"]

        dist = np.linalg.norm(fingertip - target)

        # ---------- R_a (Dense) ----------
        if self.reward_type == "dense":
            if dist < 0.05:
                return 1.0
            return -dist - np.sum(action ** 2)

        # ---------- R_b (Sparse) ----------
        elif self.reward_type == "sparse":
            return 1.0 if dist < 0.05 else 0.0

        # ---------- R_c (Step penalty) ----------
        elif self.reward_type == "step_penalty":
            return -1.0

        else:
            raise ValueError("Invalid reward_type")

    def sample_action(self):
        return np.random.uniform(
            self.action_spec.minimum,
            self.action_spec.maximum
        ).astype(np.float32)
    
#added the above wrapper
    

# def make_env(cfg):
#     """Helper function to create dm_control environment"""
#     if cfg.env == 'ball_in_cup_catch':
#         domain_name = 'ball_in_cup'
#         task_name = 'catch'
#     else:
#         domain_name = cfg.env.split('_')[0]
#         task_name = '_'.join(cfg.env.split('_')[1:])

#     env = dmc2gym.make(domain_name=domain_name,
#                        task_name=task_name,
#                        seed=cfg.seed,
#                        visualize_reward=True)
#     env.seed(cfg.seed)
#     assert env.action_space.low.min() >= -1
#     assert env.action_space.high.max() <= 1

#     return env


class Workspace(object):
    def __init__(self, cfg):
        self.work_dir = os.getcwd()
        print(f'workspace: {self.work_dir}')

        self.cfg = cfg

        self.logger = Logger(self.work_dir,
                             save_tb=cfg.log_save_tb,
                             log_frequency=cfg.log_frequency,
                             agent="sac")

        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)
        # self.env = utils.make_env(cfg)
        self.env = DMControlWrapper(
            reward_type=cfg.reward_type,
            seed=cfg.seed
        ) #modified here
        # cfg.agent.params.obs_dim = self.env.observation_space.shape[0]
        # cfg.agent.params.action_dim = self.env.action_space.shape[0]
        # cfg.agent.params.action_range = [
        #     float(self.env.action_space.low.min()),
        #     float(self.env.action_space.high.max())
        # ]
        cfg.agent.obs_dim = self.env.observation_space[0]
        cfg.agent.action_dim = self.env.action_space[0]
        cfg.agent.action_range = [-1.0, 1.0]
        self.agent = hydra.utils.instantiate(cfg.agent)

        self.replay_buffer = ReplayBuffer(self.env.observation_space.shape,
                                          self.env.action_space.shape,
                                          int(cfg.replay_buffer_capacity),
                                          self.device)

        self.video_recorder = VideoRecorder(
            self.work_dir if cfg.save_video else None)
        self.step = 0

    def evaluate(self):
        average_episode_reward = 0
        for episode in range(self.cfg.num_eval_episodes):
            obs = self.env.reset()
            self.agent.reset()
            self.video_recorder.init(enabled=(episode == 0))
            done = False
            episode_reward = 0
            while not done:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=False)
                obs, reward, done, _ = self.env.step(action)
                self.video_recorder.record(self.env)
                episode_reward += reward

            average_episode_reward += episode_reward
            self.video_recorder.save(f'{self.step}.mp4')
        average_episode_reward /= self.cfg.num_eval_episodes
        self.logger.log('eval/episode_reward', average_episode_reward,
                        self.step)
        self.logger.dump(self.step)

    def run(self):
        episode, episode_reward, done = 0, 0, True
        start_time = time.time()
        while self.step < self.cfg.num_train_steps:
            if done:
                if self.step > 0:
                    self.logger.log('train/duration',
                                    time.time() - start_time, self.step)
                    start_time = time.time()
                    self.logger.dump(
                        self.step, save=(self.step > self.cfg.num_seed_steps))

                # evaluate agent periodically
                if self.step > 0 and self.step % self.cfg.eval_frequency == 0:
                    self.logger.log('eval/episode', episode, self.step)
                    self.evaluate()

                self.logger.log('train/episode_reward', episode_reward,
                                self.step)

                obs = self.env.reset()
                self.agent.reset()
                done = False
                episode_reward = 0
                episode_step = 0
                episode += 1

                self.logger.log('train/episode', episode, self.step)

            # sample action for data collection
            if self.step < self.cfg.num_seed_steps:
                # action = self.env.action_space.sample()
                action = self.env.sample_action()
            else:
                with utils.eval_mode(self.agent):
                    action = self.agent.act(obs, sample=True)

            # run training update
            if self.step >= self.cfg.num_seed_steps:
                self.agent.update(self.replay_buffer, self.logger, self.step)

            next_obs, reward, done, _ = self.env.step(action)

            # allow infinite bootstrap
            done = float(done)
            done_no_max = 0 if episode_step + 1 == self.env._max_episode_steps else done
            episode_reward += reward

            self.replay_buffer.add(obs, action, reward, next_obs, done,
                                   done_no_max)

            obs = next_obs
            episode_step += 1
            self.step += 1


@hydra.main(config_path='config', config_name='train')
def main(cfg):
    workspace = Workspace(cfg)
    workspace.run()


if __name__ == '__main__':
    main()
