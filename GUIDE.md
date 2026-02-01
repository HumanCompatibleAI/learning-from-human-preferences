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

Once you have collected episodes, the next step is gathering human preferences by comparing pairs of episode chunks. The system presents two video sequences side-by-side and asks which one is better.

### Quick Start

```bash
# Collect 10 preferences with chunks of 5-10 timesteps
python scripts/human_preference.py --num-preferences 10 --min-duration 5 --max-duration 10

# Use custom database location
python scripts/human_preference.py --db-path my_custom_db --min-duration 5

# Filter by environment and adjust display settings
python scripts/human_preference.py --env-name TestEnv --scale 6 --fps 15
```

### How It Works

The preference collection GUI:
1. Randomly extracts two chunks from stored episodes
2. Displays them side-by-side as looping videos
3. Collects your preference via keyboard
4. Saves the comparison to the database

**Controls:**
- `←` (Left arrow) - Left sequence is better
- `→` (Right arrow) - Right sequence is better  
- `↓` (Down arrow) - Both are equal quality
- `↑` (Up arrow) - Skip this comparison
- `ESC` - Quit preference collection

### GUI Features

The OpenCV-based GUI provides:
- **Real-time video playback** - Both chunks loop continuously for easy comparison
- **Clean visual design** - Dark theme with clear labels and borders
- **Episode information** - Shows which episodes and frame ranges are being compared
- **Configurable display** - Adjust scale and playback speed
- **Frame counter** - Shows current frame position in the video loop

### Command Line Options

```bash
--num-preferences N    # Number of preferences to collect (default: 10)
--min-duration N       # Minimum chunk length in timesteps (default: 5)
--max-duration N       # Maximum chunk length in timesteps (default: same as min)
--db-path PATH         # Database location (default: project_db)
--env-name NAME        # Filter episodes by environment (default: all)
--scale N              # Scale factor for frame display (default: 4)
--fps N                # Playback speed in frames/second (default: 10)
```

### Chunk Extraction Rules

The system ensures quality comparisons by:
- **Random sampling** - Selects random episodes and random start/end points within each episode
- **Equal length chunks** - Both chunks in a comparison pair have the same length (randomly chosen between min/max)
- **Duration constraints** - Respects min/max duration settings
- **Episode filtering** - Only uses episodes long enough to contain valid chunks
- **Automatic retry** - If extraction fails, tries again with different episodes

### Database Storage

Preferences are stored in the `preferences` table with:
- References to both episode chunks (episode_id + start/end indices)
- Preference value (0.0 = prefer right, 0.5 = equal, 1.0 = prefer left)
- Timestamp of comparison
- Flag for synthetic vs. human preferences

This design allows:
- Traceability back to original episodes
- No data duplication (references only)
- Easy retrieval for training reward models

### Using in Your Own Code

```python
from drlhp.episode_storage import EpisodeStorage

storage = EpisodeStorage(db_root="project_db")

# Extract random chunks
chunks = storage.extract_random_chunks(
    min_chunk_length=5,
    max_chunk_length=10,
    num_chunks=2,
    env_name="TestEnv"  # Optional filter
)

chunk1_id, chunk1_start, chunk1_end, chunk1_obs = chunks[0]
chunk2_id, chunk2_start, chunk2_end, chunk2_obs = chunks[1]

# After showing to user and getting preference...
pref_id = storage.save_preference(
    episode1_id=chunk1_id,
    start1=chunk1_start,
    end1=chunk1_end,
    episode2_id=chunk2_id,
    start2=chunk2_start,
    end2=chunk2_end,
    preference=1.0,  # 1.0=left, 0.0=right, 0.5=equal
    is_synthetic=False
)

# Query preference statistics
pref_stats = storage.get_preference_stats()
print(f"Total preferences: {pref_stats['total_prefs']}")
print(f"Human: {pref_stats['human_prefs']}")
print(f"Synthetic: {pref_stats['synthetic_prefs']}")
```

### Observation Format Support

The GUI automatically handles:
- **Grayscale images** - Shape (H, W) or (H, W, 1)
- **RGB images** - Shape (H, W, 3)
- **Dict observation spaces** - Extracts 'frame' key or first available key
- **Array observation spaces** - Direct array access
- **Value normalization** - Converts [0, 1] to [0, 255] automatically

### Tips for Effective Preference Collection

1. **Choose appropriate chunk lengths** - Too short and it's hard to judge, too long and it's tedious
2. **Collect diverse comparisons** - Use `--env-name` to focus on specific environments if needed
3. **Take breaks** - Preference labeling can be mentally taxing
4. **Skip unclear cases** - Use the skip button when sequences are incomparable
5. **Adjust playback speed** - Use `--fps` to slow down or speed up based on your task

---

## 3. Training Reward Models

*Coming soon - Train neural networks to predict rewards from preferences*

---

## 4. Training Agents

*Coming soon - Use learned reward models to train RL agents*

---

## Architecture Details

For complete technical documentation of the storage system, see [`STORAGE_ARCHITECTURE.md`](STORAGE_ARCHITECTURE.md).
