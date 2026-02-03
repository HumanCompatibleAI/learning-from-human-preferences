import gymnasium as gym
import numpy as np
from typing import Any, Dict, Optional, SupportsFloat, Tuple
from gymnasium.core import ActType, ObsType

from drlhp.episode_storage import EpisodeStorage


class EpisodeRecorderWrapper(gym.Wrapper):
    """
    Gymnasium wrapper that records episodes to the episode storage system.
    
    This wrapper accumulates observations, actions, rewards, and other data
    during an episode and saves it to the database when the episode ends.
    """
    
    def __init__(
        self,
        env: gym.Env,
        storage: EpisodeStorage,
        env_name: str,
        agent_version: Optional[str] = None,
        metadata: Optional[Dict] = None
    ):
        """
        Initialize the episode recorder wrapper.
        
        Args:
            env: The environment to wrap
            storage: EpisodeStorage instance for saving episodes
            env_name: Name of the environment
            agent_version: Version/identifier of the agent (optional)
            metadata: Additional metadata to store with episodes (optional)
        """
        super().__init__(env)
        self.storage = storage
        self.env_name = env_name
        self.agent_version = agent_version
        self.metadata = metadata
        
        # Episode buffers
        self.reset_buffers()
        
        # Statistics
        self.episodes_recorded = 0
        
    def reset_buffers(self):
        """Reset episode recording buffers."""
        self.observations_buffer = []
        self.actions_buffer = []
        self.rewards_buffer = []
        self.terminals_buffer = []
        self.truncations_buffer = []
        self.infos_buffer = []
        
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[ObsType, Dict[str, Any]]:
        """
        Reset the environment and start a new episode recording.
        
        If there's data from a previous episode, it will be saved first.
        """
        # Save previous episode if exists
        if len(self.rewards_buffer) > 0:
            self._save_episode()
        
        # Reset buffers for new episode
        self.reset_buffers()
        
        # Reset environment
        obs, info = self.env.reset(seed=seed, options=options)
        
        # Don't store initial observation - we only store observations from steps
        # This keeps observations, actions, and rewards aligned at the same length
        
        return obs, info
    
    def step(
        self,
        action: ActType
    ) -> Tuple[ObsType, SupportsFloat, bool, bool, Dict[str, Any]]:
        """
        Execute action and record the transition.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Record transition
        self.observations_buffer.append(obs)
        self.actions_buffer.append(action)
        self.rewards_buffer.append(reward)
        self.terminals_buffer.append(terminated)
        self.truncations_buffer.append(truncated)
        self.infos_buffer.append(info)
        
        # Save episode if done
        if terminated or truncated:
            self._save_episode()
        
        return obs, reward, terminated, truncated, info
    
    def _save_episode(self):
        """Save the current episode to storage."""
        if len(self.rewards_buffer) == 0:
            return
        
        # Convert buffers to arrays
        actions = np.array(self.actions_buffer)
        rewards = np.array(self.rewards_buffer)
        terminals = np.array(self.terminals_buffer)
        truncations = np.array(self.truncations_buffer)
        
        # Handle observations (they might be dicts)
        if isinstance(self.observations_buffer[0], dict):
            # Dict observation space
            observations = {}
            for key in self.observations_buffer[0].keys():
                observations[key] = np.array([obs[key] for obs in self.observations_buffer])
        else:
            # Array observation space
            observations = np.array(self.observations_buffer)
        
        # Save to storage
        episode_id = self.storage.save_episode(
            observations=observations,
            actions=actions,
            rewards=rewards,
            terminals=terminals,
            truncations=truncations,
            infos=self.infos_buffer,
            env_name=self.env_name,
            agent_version=self.agent_version,
            metadata=self.metadata
        )
        
        self.episodes_recorded += 1
        
        # Reset buffers
        self.reset_buffers()
        
        return episode_id
    
    def close(self):
        """Close the environment, saving any remaining episode."""
        if len(self.rewards_buffer) > 0:
            self._save_episode()
        super().close()
