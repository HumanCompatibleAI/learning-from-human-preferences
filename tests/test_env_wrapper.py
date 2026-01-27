import os

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


import pytest
import gymnasium as gym
import numpy as np
from drlhp.reward_predictor_core_network import NetCNN
from drlhp import HumanPreferencesEnvWrapper
import logging
import time
import torch
from random import randint

# Create dummy environment


class DummyEnv(gym.Env):
    """
    A simplistic class that lets us mock up a gym Environment that is sufficient for our purposes
    without actually going through the whole convoluted registration process.
    """
    def __init__(self, action_space, observation_space):
        self.action_space = action_space
        self.observation_space = observation_space

    def step(self, action):
        if isinstance(self.action_space, gym.spaces.Dict):
            assert isinstance(action, dict)
        # Gymnasium expects (obs, reward, terminated, truncated, info)
        return self.observation_space.sample(), randint(0, 10), False, False, {}

    def reset(self, seed=None, options=None):
        # Gymnasium expects (obs, info)
        if seed is not None:
            np.random.seed(seed)
        return self.observation_space.sample(), {}


@pytest.fixture
def dummy_pixel_env():
    env = DummyEnv(observation_space=gym.spaces.Box(shape=(84, 84, 4), low=0, high=255, dtype=np.uint8), action_space=gym.spaces.Discrete(25))
    yield env
    # Explicit cleanup
    try:
        env.close()
    except:
        pass


def test_segment_creation(dummy_pixel_env):
    # Test that we can build up segments from environment steps

    drlhp_env = HumanPreferencesEnvWrapper(dummy_pixel_env,
                                           reward_predictor_network=NetCNN,
                                           segment_length=10,
                                           mp_context='spawn',
                                           train_reward=False, #Just collect segments for this test
                                           collect_prefs=False,
                                           prefs_dir=None,
                                           log_dir="testing_logs")

    drlhp_env.reset()

    for i in range(30):
        _ = drlhp_env.step(drlhp_env.action_space.sample())
    assert drlhp_env.segments_collected == 3
    drlhp_env.close()
    time.sleep(3)


def test_automatic_preference_collection(dummy_pixel_env):
    # Test that we can collect preference and that they're successfully added to the PrefDB

    drlhp_env = HumanPreferencesEnvWrapper(dummy_pixel_env,
                                           reward_predictor_network=NetCNN,
                                           segment_length=10,
                                           mp_context='spawn',
                                           train_reward=False,
                                           collect_prefs=True, # Do collect preferences into a pref_db, but don't train the reward predictor
                                           prefs_dir=None,
                                           log_dir="testing_logs",
                                           pref_interface_log_level=logging.DEBUG)

    drlhp_env.reset()
    # Give processes time to start up
    time.sleep(2)

    # Generate enough steps to create sufficient segments
    # Need 10 segments minimum for PrefInterface to start
    # segment_length=10, so need 100+ steps
    for i in range(120):
        _ = drlhp_env.step(drlhp_env.action_space.sample())
        # Add small delay every 10 steps to allow queue to drain
        if i % 10 == 0 and i > 0:
            time.sleep(0.5)

    # Wait for preferences to be generated and stored
    time.sleep(10)

    print(f"Size of pref DB: {drlhp_env.pref_db_size.value}")
    assert drlhp_env.pref_db_size.value > 1, f"Expected pref_db_size > 1, got {drlhp_env.pref_db_size.value}"
    drlhp_env.close()
    time.sleep(3)


def test_reward_training(dummy_pixel_env):
    # Test that we can take at least 5 training steps of the reward predictor, and successfully switch to
    # using that for our reward once that many steps are taken
    drlhp_env = HumanPreferencesEnvWrapper(dummy_pixel_env,
                                           reward_predictor_network=NetCNN,
                                           segment_length=5,
                                           mp_context='spawn',
                                           n_initial_training_steps=5,
                                           n_initial_prefs=4,
                                           train_reward=True,
                                           collect_prefs=True,
                                           pref_interface_log_level=logging.DEBUG,
                                           reward_predictor_log_level=logging.DEBUG,
                                           env_wrapper_log_level=logging.DEBUG,
                                           prefs_dir=None,
                                           log_dir="testing_logs")

    drlhp_env.reset()
    # Give processes time to start
    time.sleep(2)

    # Generate more steps with pauses to allow queue drainage
    for i in range(200):
        _ = drlhp_env.step(drlhp_env.action_space.sample())
        # Add small delay every 20 steps
        if i % 20 == 0 and i > 0:
            time.sleep(0.3)

    # Wait for training to complete
    time.sleep(15)

    
    # Take one more step to trigger the switch to reward predictor
    # (the switch only happens during step() calls)
    _ = drlhp_env.step(drlhp_env.action_space.sample())
    print(f"Training steps taken: {drlhp_env.reward_training_steps.value}")
    print(f"Pref DB size: {drlhp_env.pref_db_size.value}")
    assert drlhp_env.using_reward_from_predictor, \
        f"Expected using_reward_from_predictor=True, but got False. Training steps: {drlhp_env.reward_training_steps.value}, DB size: {drlhp_env.pref_db_size.value}"
    drlhp_env.close()
    time.sleep(3)
