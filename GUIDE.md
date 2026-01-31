# DRLHP Usage Guide

This guide covers the four main workflows for Deep Reinforcement Learning from Human Preferences:

1. **Collecting Episodes** - Run agents in environments and store trajectories
2. **Collecting Preferences** - Present episode chunks to humans for pairwise comparison
3. **Training Reward Models** - Learn reward functions from human preferences
4. **Training Agents** - Use learned rewards to train RL agents

---

## 1. Collecting Episodes

The first step is collecting episode data from agents interacting with environments. Episodes are stored in a hybrid SQLite + filesystem database for efficient storage and retrieval.

### Quick Start

```bash
# Collect 100 episodes using random agent
python scripts/collect_trajectories.py --num-episodes 100 --seed 42

# Specify custom database location
python scripts/collect_trajectories.py --num-episodes 50 --db-path my_custom_db
```

### How It Works

The collection process uses two key components:

1. **`EpisodeStorage`** (`drlhp/episode_storage.py`) - Manages the database
   - Stores episode metadata in SQLite
   - Saves observations/actions/rewards in compressed `.npz` files
   - Provides query interface for filtering episodes

2. **`EpisodeRecorderWrapper`** (`drlhp/episode_recorder.py`) - Gymnasium wrapper
   - Wraps any Gymnasium environment
   - Automatically records episodes during rollout
   - Saves to database when episode terminates

### Database Structure

Episodes are stored in `project_db/` (default):
```
project_db/
├── metadata.db          # SQLite database with episode metadata
└── episodes/
    ├── ep_00000001.npz  # Compressed episode data
    ├── ep_00000002.npz
    └── ...
```

### Using in Your Own Code

```python
from drlhp.episode_storage import EpisodeStorage
from drlhp.episode_recorder import EpisodeRecorderWrapper
import gymnasium as gym

# Initialize storage
storage = EpisodeStorage(db_root="project_db")

# Wrap your environment
env = gym.make("YourEnv")
env = EpisodeRecorderWrapper(
    env=env,
    storage=storage,
    env_name="YourEnv",
    agent_version="v1.0",  # Optional: track which agent generated data
    metadata={"notes": "Custom metadata"}  # Optional
)

# Use environment normally - episodes are saved automatically
obs, info = env.reset()
while not done:
    action = agent.act(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

### Querying Episodes

```python
from drlhp.episode_storage import EpisodeStorage

storage = EpisodeStorage(db_root="project_db")

# Get database statistics
stats = storage.get_stats()
print(f"Total episodes: {stats['total_episodes']}")
print(f"Average reward: {stats['avg_reward']}")

# Query by criteria
high_reward_eps = storage.query_episodes(min_total_reward=10.0)
long_episodes = storage.query_episodes(min_length=100)
specific_agent = storage.query_episodes(agent_version="v1.0", limit=50)

# Load specific episode
episode_data = storage.load_episode(episode_id=1)
observations = episode_data['observations']
actions = episode_data['actions']
rewards = episode_data['rewards']
```

### What Gets Stored

For each episode:
- **Observations** - Full observation history (supports dict and array spaces)
- **Actions** - Actions taken by the agent
- **Rewards** - Original environment rewards
- **Terminals** - Episode termination flags
- **Truncations** - Episode truncation flags (e.g., time limits)
- **Infos** - Info dictionaries from each step
- **Metadata** - Environment name, agent version, timestamp, custom metadata

Plus computed metrics for fast queries:
- Episode length
- Total reward
- Cumulative rewards (for chunk filtering)
- Observation/action space types

---

## 2. Collecting Preferences

*Coming soon - Present episode chunks to humans for pairwise comparison*

---

## 3. Training Reward Models

*Coming soon - Train neural networks to predict rewards from preferences*

---

## 4. Training Agents

*Coming soon - Use learned reward models to train RL agents*

---

## Architecture Details

For complete technical documentation of the storage system, see [`STORAGE_ARCHITECTURE.md`](STORAGE_ARCHITECTURE.md).
