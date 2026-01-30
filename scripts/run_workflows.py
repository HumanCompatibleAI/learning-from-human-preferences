import sys
import os
import argparse

# Add parent directory to path to import the environment
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from drlhp import HumanPreferencesEnvWrapper
from envs.test.env import TestEnv


def workflow_1_default(args):
    """
    Default workflow - Collecting human preferences & training reward.

    This creates an environment that spins off both preference acquisition
    and reward training processes, switching to predicted reward after
    n_initial_training_steps.
    """
    print("\n" + "="*70)
    print("WORKFLOW 1: Default - Collecting Human Preferences & Training Reward")
    print("="*70 + "\n")

    env = TestEnv()
    wrapped_env = HumanPreferencesEnvWrapper(
        env,
        segment_length=args.segment_length,
        synthetic_prefs=args.synthetic_preferences,
        n_initial_training_steps=args.n_initial_training_steps
    )

    print(f"Environment created with:")
    print(f"  - Segment length: {args.segment_length}")
    print(f"  - Synthetic preferences: {args.synthetic_preferences}")
    print(f"  - Initial training steps: {args.n_initial_training_steps}")
    print(f"\nEnvironment will collect preferences and train reward model.")
    print(f"After {args.n_initial_training_steps} training steps, it will switch to predicted rewards.")

    return wrapped_env


def workflow_2_collect_only(args):
    """
    Collecting preferences, but not training reward.

    Useful for batch-collecting preferences to save and use later.
    Call wrapped_env.save_prefs() to save preferences to file.
    """
    print("\n" + "="*70)
    print("WORKFLOW 2: Collecting Preferences (No Training)")
    print("="*70 + "\n")

    env = TestEnv()
    wrapped_env = HumanPreferencesEnvWrapper(
        env,
        synthetic_prefs=args.synthetic_preferences,
        collect_prefs=True,
        train_reward=False,
        log_dir=args.log_dir
    )

    print(f"Environment created with:")
    print(f"  - Synthetic preferences: {args.synthetic_preferences}")
    print(f"  - Log directory: {args.log_dir}")
    print(f"\nEnvironment will collect preferences WITHOUT training.")
    print(f"Running RL loop to collect segments...")
    print()
    
    # Run RL loop to collect segments
    num_episodes = args.num_episodes
    total_steps = 0
    
    for episode in range(num_episodes):
        obs, info = wrapped_env.reset()
        episode_reward = 0
        episode_steps = 0
        done = False
        
        print(f"Episode {episode + 1}/{num_episodes}:", end=" ")
        
        while not done:
            # Random action for now (in real use, you'd use a policy)
            action = wrapped_env.action_space.sample()
            obs, reward, terminated, truncated, info = wrapped_env.step(action)
            
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            
            done = terminated or truncated
        
        print(f"Steps: {episode_steps}, Reward: {episode_reward:.2f}")
    
    print(f"\nCompleted {num_episodes} episodes ({total_steps} total steps)")
    print(f"\nCall wrapped_env.save_prefs() to save to {args.log_dir}/train.pkl.gz and val.pkl.gz")

    return wrapped_env


def workflow_3_train_from_prefs(args):
    """
    Training reward from pre-collected preferences.

    Loads preferences from prefs_dir and trains a reward model,
    saving checkpoints at specified intervals.
    """
    print("\n" + "="*70)
    print("WORKFLOW 3: Training Reward from Pre-collected Preferences")
    print("="*70 + "\n")

    if args.prefs_dir is None:
        print("ERROR: --prefs_dir is required for workflow 3")
        sys.exit(1)

    env = TestEnv()
    wrapped_env = HumanPreferencesEnvWrapper(
        env,
        prefs_dir=args.prefs_dir,
        collect_prefs=False,
        train_reward=True,
        reward_predictor_ckpt_interval=args.ckpt_interval,
        log_dir=args.log_dir
    )

    print(f"Environment created with:")
    print(f"  - Preferences directory: {args.prefs_dir}")
    print(f"  - Checkpoint interval: {args.ckpt_interval}")
    print(f"  - Log directory: {args.log_dir}")
    print(f"\nEnvironment will load preferences and train reward model.")
    print(f"Checkpoints will be saved to {args.log_dir}/reward_predictor_checkpoints/")

    return wrapped_env


def workflow_4_pretrained(args):
    """
    Using a pretrained reward model without additional training.

    Loads a pretrained reward predictor and uses it for reward prediction
    without further training or preference collection.
    """
    print("\n" + "="*70)
    print("WORKFLOW 4: Using Pretrained Reward Model")
    print("="*70 + "\n")

    if args.pretrained_dir is None:
        print("ERROR: --pretrained_dir is required for workflow 4")
        sys.exit(1)

    env = TestEnv()
    wrapped_env = HumanPreferencesEnvWrapper(
        env,
        pretrained_reward_predictor_dir=args.pretrained_dir,
        collect_prefs=False,
        train_reward=False
    )

    print(f"Environment created with:")
    print(f"  - Pretrained model directory: {args.pretrained_dir}")
    print(f"\nEnvironment will use pretrained reward model.")
    print(f"Using reward from predictor: {wrapped_env.using_reward_from_predictor}")
    print(f"\nYou can call:")
    print(f"  - wrapped_env.switch_to_true_reward() to use environment reward")
    print(f"  - wrapped_env.switch_to_predicted_reward() to use predicted reward")

    return wrapped_env


def main():
    parser = argparse.ArgumentParser(
        description="Run DRLHP workflows with TestEnv",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available workflows:
  1 : Default - Collecting human preferences & training reward
  2 : Collecting preferences, but not training reward
  3 : Training reward from pre-collected preferences
  4 : Using a pretrained reward model without additional training

Examples:
  python run_workflows.py 1 --segment_length 100 --n_initial_training_steps 10
  python run_workflows.py 2 --log_dir ./my_prefs --synthetic_preferences --num_episodes 20
  python run_workflows.py 3 --prefs_dir ./my_prefs --ckpt_interval 5
  python run_workflows.py 4 --pretrained_dir ./logs/reward_predictor_checkpoints
        """
    )

    parser.add_argument(
        'workflow',
        type=int,
        choices=[1, 2, 3, 4],
        help='Workflow number to run (1-4)'
    )

    # Common arguments
    parser.add_argument(
        '--log_dir',
        type=str,
        default='drlhp_logs',
        help='Directory for logs and checkpoints (default: drlhp_logs)'
    )

    parser.add_argument(
        '--synthetic_preferences',
        action='store_true',
        help='Use synthetic preferences instead of human GUI'
    )

    # Workflow 1 arguments
    parser.add_argument(
        '--segment_length',
        type=int,
        default=100,
        help='Length of segments for preference collection (default: 100)'
    )

    parser.add_argument(
        '--n_initial_training_steps',
        type=int,
        default=10,
        help='Number of training steps before switching to predicted reward (default: 10)'
    )
    
    # Workflow 2 arguments
    parser.add_argument(
        '--num_episodes',
        type=int,
        default=10,
        help='Number of episodes to run for collection (default: 10)'
    )

    # Workflow 3 arguments
    parser.add_argument(
        '--prefs_dir',
        type=str,
        help='Directory containing pre-collected preferences (required for workflow 3)'
    )

    parser.add_argument(
        '--ckpt_interval',
        type=int,
        default=10,
        help='Checkpoint interval for reward predictor (default: 10)'
    )

    # Workflow 4 arguments
    parser.add_argument(
        '--pretrained_dir',
        type=str,
        help='Directory containing pretrained reward predictor (required for workflow 4)'
    )

    args = parser.parse_args()

    # Execute the selected workflow
    workflows = {
        1: workflow_1_default,
        2: workflow_2_collect_only,
        3: workflow_3_train_from_prefs,
        4: workflow_4_pretrained
    }

    try:
        wrapped_env = workflows[args.workflow](args)

        print("\n" + "-"*70)
        print("Environment successfully created!")
        print("-"*70)
        print("\nYou can now use this environment with your RL algorithm.")
        print("The environment is stored in the 'wrapped_env' variable.")
        print("\nTo run a simple test, you could add code like:")
        print("  obs, info = wrapped_env.reset()")
        print("  for _ in range(100):")
        print("      action = wrapped_env.action_space.sample()")
        print("      obs, reward, terminated, truncated, info = wrapped_env.step(action)")
        print("      if terminated or truncated:")
        print("          obs, info = wrapped_env.reset()")

        # Keep environment alive
        input("\nPress Enter to close...")
        wrapped_env.close()

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
