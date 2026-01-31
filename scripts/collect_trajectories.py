#!/usr/bin/env python3
"""
Script to collect trajectories from an environment and store them in the episode database.

Usage:
    python scripts/collect_trajectories.py --num-episodes 100 --db-path project_db
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path to import local modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from envs.test.env import TestEnv
from drlhp.episode_storage import EpisodeStorage
from drlhp.episode_recorder import EpisodeRecorderWrapper


def random_agent(env):
    """Simple random agent for collecting episodes."""
    return env.action_space.sample()


def collect_episodes(num_episodes: int, db_path: str = "project_db", seed: int = None):
    """
    Collect episodes from the test environment using a random agent.
    
    Args:
        num_episodes: Number of episodes to collect
        db_path: Path to database root directory
        seed: Random seed for reproducibility
    """
    print(f"Initializing episode storage at: {db_path}")
    storage = EpisodeStorage(db_root=db_path)
    
    # Print initial stats
    initial_stats = storage.get_stats()
    print(f"Initial database stats:")
    print(f"  Total episodes: {initial_stats['total_episodes']}")
    print(f"  Total steps: {initial_stats['total_steps']}")
    print()
    
    # Create environment
    print("Creating test environment...")
    env = TestEnv()
    
    # Wrap with episode recorder
    env = EpisodeRecorderWrapper(
        env=env,
        storage=storage,
        env_name="TestEnv",
        agent_version="random",
        metadata={"description": "Random agent collecting test episodes"}
    )
    
    print(f"Collecting {num_episodes} episodes...")
    print("-" * 60)
    
    for episode_num in range(num_episodes):
        obs, info = env.reset(seed=seed + episode_num if seed is not None else None)
        
        episode_reward = 0
        episode_length = 0
        
        terminated = False
        truncated = False
        
        while not (terminated or truncated):
            action = random_agent(env)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_length += 1
        
        # Episode is automatically saved by the wrapper
        print(f"Episode {episode_num + 1}/{num_episodes} | "
              f"Length: {episode_length} | "
              f"Reward: {episode_reward:.2f} | "
              f"White: {info.get('is_white_episode', 'N/A')}")
    
    env.close()
    
    print("-" * 60)
    print()
    
    # Print final stats
    final_stats = storage.get_stats()
    print("Final database stats:")
    print(f"  Total episodes: {final_stats['total_episodes']}")
    print(f"  Total steps: {final_stats['total_steps']}")
    print(f"  Average episode length: {final_stats['avg_length']:.2f}")
    print(f"  Average episode reward: {final_stats['avg_reward']:.2f}")
    print()
    
    # Show some query examples
    print("Query examples:")
    
    # Query by reward
    high_reward_episodes = storage.query_episodes(min_total_reward=5.0)
    print(f"  Episodes with reward >= 5.0: {len(high_reward_episodes)}")
    
    low_reward_episodes = storage.query_episodes(max_total_reward=-5.0)
    print(f"  Episodes with reward <= -5.0: {len(low_reward_episodes)}")
    
    # Query by length
    long_episodes = storage.query_episodes(min_length=10)
    print(f"  Episodes with length >= 10: {len(long_episodes)}")
    
    print()
    print("Collection complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Collect trajectories from test environment"
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=10,
        help="Number of episodes to collect (default: 10)"
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="project_db",
        help="Path to database root directory (default: project_db)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (default: None)"
    )
    
    args = parser.parse_args()
    
    collect_episodes(
        num_episodes=args.num_episodes,
        db_path=args.db_path,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
