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
# Collect 10 preferences with chunks of 5-10 timesteps (interactive GUI)
python scripts/collect_preferences.py --num-preferences 10 --min-duration 5 --max-duration 10

# Automatically generate 100 preferences based on cumulative rewards
python scripts/collect_preferences.py --num-preferences 100 --min-duration 5 --auto

# Use custom database location
python scripts/collect_preferences.py --db-path my_custom_db --min-duration 5

# Filter by environment and adjust display settings
python scripts/collect_preferences.py --env-name TestEnv --scale 6 --fps 15
```

### How It Works

The script supports two modes of operation:

#### Interactive Mode (Default)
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

#### Automatic Mode (`--auto`)
For generating synthetic preferences based on true rewards:
1. Randomly extracts two chunks from stored episodes
2. Calculates cumulative reward for each chunk (reward at chunk end minus reward at chunk start)
3. Automatically prefers the chunk with higher reward accumulation
4. If rewards are exactly equal, marks preference as "equal"
5. Saves preferences marked as synthetic to the database

This mode is useful for:
- Quickly generating large training datasets
- Creating ground-truth baselines for comparison
- Testing reward model training pipelines
- Bootstrapping training before collecting human preferences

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
--auto                 # Automatically generate preferences from rewards (no GUI)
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
- Flag for synthetic vs. human preferences (`is_synthetic=True` for automatic mode, `False` for interactive)

This design allows:
- Traceability back to original episodes
- No data duplication (references only)
- Easy retrieval for training reward models
- Distinction between human judgments and synthetic labels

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

#### Interactive Mode
1. **Choose appropriate chunk lengths** - Too short and it's hard to judge, too long and it's tedious
2. **Collect diverse comparisons** - Use `--env-name` to focus on specific environments if needed
3. **Take breaks** - Preference labeling can be mentally taxing
4. **Skip unclear cases** - Use the skip button when sequences are incomparable
5. **Adjust playback speed** - Use `--fps` to slow down or speed up based on your task

#### Automatic Mode
1. **Quality depends on environment rewards** - Only use when environment rewards reflect the desired behavior
2. **Fast dataset generation** - Can quickly generate thousands of synthetic preferences for initial training
3. **Combine with human data** - Use synthetic preferences for pre-training, then fine-tune with human labels
4. **Monitor distributions** - Check that automatic preferences aren't too imbalanced (e.g., all prefer one side)

---

## 3. Training Reward Models

After collecting human preferences, the next step is training a neural network to predict which trajectory segments a human would prefer. This learned reward function can then be used to train RL agents.

### Quick Start

```bash
# Train reward model with default settings
python scripts/train_reward_model.py --epochs 50

# Customize training parameters
python scripts/train_reward_model.py \
    --db-path project_db \
    --epochs 100 \
    --batch-size 32 \
    --lr 1e-4 \
    --val-split 0.2

# Enable regularization
python scripts/train_reward_model.py \
    --epochs 50 \
    --dropout 0.1 \
    --batchnorm

# Train on GPU with more workers
python scripts/train_reward_model.py \
    --epochs 50 \
    --device cuda \
    --num-workers 8
```

### How It Works

The reward model training follows the approach from Christiano et al. (2017):

1. **Core Architecture** - A CNN processes individual frames to predict per-frame rewards
2. **Temporal Aggregation** - Frame rewards are summed across trajectory chunks
3. **Preference Prediction** - Softmax over summed rewards predicts human preference
4. **Training Objective** - Cross-entropy loss between predicted and actual preferences

**Key Components:**

- **`PreferenceDataset`** (`scripts/train_reward_model.py`) - PyTorch Dataset that loads preference pairs from the database
- **`RewardPredictor`** (`scripts/train_reward_model.py`) - Wrapper that compares trajectory chunks
- **`NetCNN`** (`drlhp/reward_predictor_core_network.py`) - CNN that processes frames to produce rewards
- **`RewardPredictorEnsemble`** (`drlhp/reward_predictor.py`) - Ensemble training infrastructure for advanced use cases

### Network Architecture

The core CNN follows the paper's specification:

```
Input: (batch_size, T, 84, 84, 4)  # T frames, 84x84 pixels, 4 channels (frame stack)

Per-frame processing:
  Conv1: 7x7, stride 3, 16 filters → Leaky ReLU → Optional Dropout
  Conv2: 5x5, stride 2, 16 filters → Leaky ReLU → Optional Dropout  
  Conv3: 3x3, stride 1, 16 filters → Leaky ReLU → Optional Dropout
  Conv4: 3x3, stride 1, 16 filters → Leaky ReLU
  Flatten: 16 × 7 × 7 = 784 units
  Dense1: 64 units → Leaky ReLU
  Dense2: 1 unit (scalar reward per frame)

Temporal aggregation:
  Sum rewards across T frames for each trajectory chunk
  
Preference prediction:
  Softmax([sum_rewards_chunk1, sum_rewards_chunk2]) → (batch_size, 2)
```

### Command Line Options

```bash
--db-path PATH           # Database location (default: project_db)
--epochs N              # Number of training epochs (default: 50)
--batch-size N          # Batch size (default: 32)
--lr FLOAT              # Learning rate (default: 1e-4)
--val-split FLOAT       # Validation split fraction (default: 0.2)
--dropout FLOAT         # Dropout probability (default: 0.0)
--batchnorm             # Enable batch normalization (default: False)
--device DEVICE         # 'cpu' or 'cuda' (default: auto-detect)
--log-dir PATH          # TensorBoard log directory (default: drlhp_logs/reward_model)
--num-workers N         # DataLoader workers (default: 4)
--seed N                # Random seed (default: 42)
--model-version NAME    # Model version name (default: auto-generated v001, v002, etc.)
```

### Training Process

The training script performs the following:

1. **Load Preferences** - Queries all preferences from the database
2. **Train/Val Split** - Randomly splits preferences (default 80/20)
3. **Create Datasets** - Builds PyTorch datasets that load chunks on-demand
4. **Initialize Model** - Creates CNN and optimizer
5. **Training Loop** - Trains for specified epochs with periodic validation
6. **Model Saving** - Saves trained model to database with metadata

### Monitoring Training

The script logs metrics to TensorBoard:

```bash
# Start TensorBoard (while training is running or after)
tensorboard --logdir=drlhp_logs/reward_model

# View in browser at http://localhost:6006
```

**Logged Metrics:**

- `train/loss_step` - Training loss per batch
- `train/accuracy_step` - Training accuracy per batch  
- `train/loss_epoch` - Average training loss per epoch
- `train/accuracy_epoch` - Average training accuracy per epoch
- `val/loss` - Validation loss per epoch
- `val/accuracy` - Validation accuracy per epoch

**Accuracy** measures whether the model correctly predicts which trajectory chunk the human preferred. Target accuracy depends on:
- Quality of preference labels (consistent human judgments)
- Difficulty of the task (some comparisons are genuinely ambiguous)
- Amount of training data

Typical accuracy: 60-85% is reasonable, 50% means random guessing, >90% may indicate overfitting.

### Model Storage

Trained models are saved to the database according to the storage architecture:

**Database Table:** `reward_models`
```sql
- model_id: Unique identifier (auto-incremented)
- version: Human-readable version (e.g., "v001", "v002")  
- filepath: Path to saved PyTorch checkpoint
- trained_on_n_prefs: Number of preferences used
- train_loss: Final training loss
- val_loss: Final validation loss
- training_date: ISO timestamp
- min_pref_id: Minimum preference ID in training set
- max_pref_id: Maximum preference ID in training set
- architecture_json: Network architecture details
- hyperparams_json: Training hyperparameters
- notes: Optional notes field
```

**Checkpoint Files:** Saved to `project_db/reward_models/`
```
project_db/reward_models/
├── reward_model_v001.pt
├── reward_model_v002.pt
└── ...
```

Each checkpoint contains:
- Model state dict (network weights)
- Hyperparameters used for training
- Observation shape

### Using Trained Models

```python
from drlhp.episode_storage import EpisodeStorage
import torch
import sqlite3

# Connect to database
storage = EpisodeStorage(db_root="project_db")
conn = sqlite3.connect(storage.db_path)
cursor = conn.cursor()

# Query latest model
cursor.execute("""
    SELECT model_id, version, filepath, architecture_json
    FROM reward_models
    ORDER BY training_date DESC
    LIMIT 1
""")
model_id, version, filepath, arch_json = cursor.fetchone()
conn.close()

print(f"Loading model {version} (ID: {model_id})")

# Load checkpoint
checkpoint = torch.load(storage.db_root / filepath)
model_state = checkpoint['model_state_dict']
obs_shape = checkpoint['obs_shape']
hyperparams = checkpoint['hyperparams']

# Reconstruct model
from drlhp.reward_predictor_core_network import NetCNN

core_network = NetCNN(
    batchnorm=hyperparams['batchnorm'],
    dropout=hyperparams['dropout']
)
model = RewardPredictor(core_network, obs_shape)
model.load_state_dict(model_state)
model.eval()

# Use model to predict rewards for new observations
import numpy as np

# observations shape: (num_frames, height, width, channels)
observations = np.random.rand(10, 84, 84, 4).astype(np.float32)
obs_tensor = torch.from_numpy(observations)

with torch.no_grad():
    # Get per-frame rewards
    rewards = core_network(obs_tensor)
    print(f"Predicted rewards: {rewards}")
```

### Ensemble Training (Advanced)

For more robust reward predictions, you can train an ensemble:

```python
from drlhp.reward_predictor import RewardPredictorEnsemble
from drlhp.reward_predictor_core_network import NetCNN
import logging

# Setup logger
logger = logging.getLogger('reward_training')

# Create ensemble with 3 members
ensemble = RewardPredictorEnsemble(
    core_network_cls=NetCNN,
    obs_shape=(84, 84, 4),
    logger=logger,
    lr=1e-4,
    batchnorm=False,
    dropout=0.0,
    n_preds=3,  # Number of ensemble members
    log_dir='drlhp_logs/ensemble',
    device='cuda'
)

# Initialize networks
ensemble.init_network()

# Train ensemble (requires PreferenceDatabase format)
# See drlhp/reward_predictor.py for details
ensemble.train(prefs_train, prefs_val, val_interval=100)

# Use ensemble for predictions (automatically averages across members)
observations = np.random.rand(10, 84, 84, 4).astype(np.float32)
rewards = ensemble.reward(observations)  # Returns normalized rewards
```

### Tips for Effective Training

1. **Collect Sufficient Preferences**
   - Minimum: ~100 preferences for simple tasks
   - Recommended: 500-2000+ for complex tasks
   - More diverse preferences → better generalization

2. **Monitor Validation Loss**
   - If val_loss >> train_loss → overfitting
   - Consider: dropout, less epochs, more data
   - If both losses are high → underfitting
   - Consider: more epochs, larger network, lower dropout

3. **Check Accuracy**
   - >50% means learning something useful
   - 60-85% is typical and healthy
   - <55% may indicate noisy labels or insufficient data
   - >95% may indicate overfitting

4. **Regularization**
   - Start without dropout/batchnorm
   - Add if you see overfitting
   - Typical dropout: 0.1-0.3

5. **Learning Rate**
   - Default 1e-4 works well
   - If loss plateaus early, try 1e-3
   - If training is unstable, try 1e-5

6. **Hardware**
   - CPU: Fine for small datasets (<1000 prefs)
   - GPU: Recommended for >1000 prefs or faster iteration
   - Use `--device cuda` and increase `--num-workers`

### Troubleshooting

**"No preferences found in database"**
- Run `python scripts/collect_preferences.py` first to collect preferences

**"Out of memory" errors**
- Reduce `--batch-size` (try 16 or 8)
- Reduce `--num-workers`
- Use CPU if GPU memory is limited

**Low accuracy (<55%)**
- Collect more preferences
- Check preference quality (are choices consistent?)
- Try training longer (`--epochs 100`)

**Training too slow**
- Use GPU (`--device cuda`)
- Increase `--num-workers` (up to CPU cores)
- Increase `--batch-size` if memory allows

**Model not improving after many epochs**
- May have reached performance ceiling
- Collect more diverse preferences
- Try different architectures (modify `NetCNN`)

---

## 4. Training Agents

*Coming soon - Use learned reward models to train RL agents*

---

## Architecture Details

For complete technical documentation of the storage system, see [`STORAGE_ARCHITECTURE.md`](STORAGE_ARCHITECTURE.md).
