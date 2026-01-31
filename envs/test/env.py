import gymnasium as gym
import numpy as np
from gymnasium import spaces


class TestEnv(gym.Env):
    """A simple test environment with black/white episodes."""
    
    metadata = {"render_modes": []}
    
    def __init__(self):
        super().__init__()
        
        self.observation_space = spaces.Dict({
            "frame": spaces.Box(
                low=0, high=255, shape=(84, 84, 3), dtype=np.uint8
            )
        })
        self.action_space = spaces.Discrete(2)
        
        self.max_steps = 10
        self.current_step = 0
        self.is_white_episode = None
        self.observation = None
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Randomly choose white or black episode (50% each)
        self.is_white_episode = self.np_random.random() < 0.5
        
        # Initialize with gray image (128) across all RGB channels
        self.observation = np.full((84, 84, 3), 128, dtype=np.uint8)
        
        self.current_step = 0
        
        info = {"is_white_episode": self.is_white_episode}
        
        return {"frame": self.observation.copy()}, info
    
    def step(self, action):
        self.current_step += 1
        
        # At each step, change 10% of remaining gray pixels
        # Find all gray pixels (value 128 across all channels)
        gray_mask = (self.observation[:, :, 0] == 128) & \
                    (self.observation[:, :, 1] == 128) & \
                    (self.observation[:, :, 2] == 128)
        gray_indices = np.where(gray_mask.flatten())[0]
        
        if len(gray_indices) > 0:
            num_gray_pixels = len(gray_indices)
            num_pixels_to_change = int(0.1 * num_gray_pixels)
            
            if num_pixels_to_change > 0:
                # Randomly select gray pixels to change
                selected_indices = self.np_random.choice(
                    gray_indices, size=num_pixels_to_change, replace=False
                )
                
                # Determine how many pixels should be white vs black
                if self.is_white_episode:
                    # 90% white, 10% black
                    num_white = int(0.9 * num_pixels_to_change)
                    num_black = num_pixels_to_change - num_white
                else:
                    # 90% black, 10% white
                    num_black = int(0.9 * num_pixels_to_change)
                    num_white = num_pixels_to_change - num_black
                
                # Shuffle selected indices and assign colors
                shuffled_indices = self.np_random.permutation(selected_indices)
                
                # Convert flat indices to 2D coordinates
                rows = shuffled_indices // 84
                cols = shuffled_indices % 84
                
                # Set white pixels (255) across all RGB channels
                self.observation[rows[:num_white], cols[:num_white], :] = 255
                
                # Set black pixels (0) across all RGB channels
                self.observation[rows[num_white:num_white+num_black], cols[num_white:num_white+num_black], :] = 0
        
        # Calculate reward: +1 for black episode, -1 for white episode
        reward = -1.0 if self.is_white_episode else 1.0
        
        # Episode terminates after 10 steps
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        info = {"is_white_episode": self.is_white_episode}
        
        return {"frame": self.observation.copy()}, reward, terminated, truncated, info
    
    def render(self):
        pass
    
    def close(self):
        pass
