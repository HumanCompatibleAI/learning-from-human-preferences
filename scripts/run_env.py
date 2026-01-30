import sys
import os

# Add parent directory to path to import the environment
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib.pyplot as plt
import numpy as np
from envs.test.env import TestEnv


def run_episode(env, seed=None):
    """Run a single episode and visualize each step."""
    obs, info = env.reset(seed=seed)
    episode_type = "WHITE" if info["is_white_episode"] else "BLACK"
    
    # Create figure for visualization with interactive mode
    plt.ion()
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.suptitle(f'Episode Type: {episode_type}', fontsize=16, fontweight='bold')
    
    # Show initial state (after reset)
    im = ax.imshow(obs[:, :, 0], cmap='gray', vmin=0, vmax=255)
    ax.set_title('Step 0 (Reset)')
    ax.axis('off')
    plt.draw()
    plt.pause(1.0)
    
    total_reward = 0
    
    # Run 10 steps
    for step in range(1, 11):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total_reward += reward
        
        # Update the image
        im.set_data(obs[:, :, 0])
        ax.set_title(f'Step {step} | Reward: {reward:+.0f} | Total: {total_reward:+.0f}')
        plt.draw()
        plt.pause(0.5)
        
        if terminated or truncated:
            break
    
    plt.ioff()
    plt.pause(2.0)
    plt.close()


def main():
    # Create environment
    env = TestEnv()
    
    # Run multiple episodes
    try:
        num_episodes = 3
        for i in range(num_episodes):
            print(f"\nRunning episode {i+1}/{num_episodes}...")
            run_episode(env)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    
    env.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
