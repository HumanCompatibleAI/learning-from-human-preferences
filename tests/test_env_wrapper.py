import os
# Set environment variable before importing TensorFlow
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


import pytest
import gymnasium as gym
import numpy as np
#from stable_baselines.common.atari_wrappers import FrameStack
from drlhp.reward_predictor_core_network import net_cnn
from drlhp import HumanPreferencesEnvWrapper
import logging
import time
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()  # Required for v1 API compatibility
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
    env = DummyEnv(observation_space=gym.spaces.Box(shape=(64, 64, 3), low=0, high=255), action_space=gym.spaces.Discrete(25))
    # env = FrameStack(env, n_frames=4)
    return env


def test_segment_creation(dummy_pixel_env):
    # Test that we can build up segments from environment steps

    drlhp_env = HumanPreferencesEnvWrapper(dummy_pixel_env,
                                           reward_predictor_network=net_cnn,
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

    tf.compat.v1.reset_default_graph()

    drlhp_env = HumanPreferencesEnvWrapper(dummy_pixel_env,
                                           reward_predictor_network=net_cnn,
                                           segment_length=10,
                                           mp_context='spawn',
                                           train_reward=False,
                                           collect_prefs=True, # Do collect preferences into a pref_db, but don't train the reward predictor
                                           prefs_dir=None,
                                           log_dir="testing_logs",
                                           pref_interface_log_level=logging.DEBUG)

    drlhp_env.reset()
    time.sleep(8)
    for i in range(100):
        _ = drlhp_env.step(drlhp_env.action_space.sample())
    time.sleep(15)
    assert drlhp_env.pref_db_size.value > 1
    print(f"Size of pref DB: {drlhp_env.pref_db_size.value}")
    drlhp_env.close()
    time.sleep(3)


def test_reward_training(dummy_pixel_env):
    # Test that we can take at least 5 training steps of the reward predictor, and successfully switch to
    # using that for our reward once that many steps are taken
    tf.compat.v1.reset_default_graph()
    drlhp_env = HumanPreferencesEnvWrapper(dummy_pixel_env,
                                           reward_predictor_network=net_cnn,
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
    time.sleep(8)
    for i in range(150):
        _ = drlhp_env.step(drlhp_env.action_space.sample())
    time.sleep(20)
    _ = drlhp_env.step(drlhp_env.action_space.sample())
    print(f"Training steps taken: {drlhp_env.reward_training_steps.value}")
    print(f"Pref DB size: {drlhp_env.pref_db_size.value}")
    assert drlhp_env.using_reward_from_predictor
    drlhp_env.close()
    time.sleep(3)
