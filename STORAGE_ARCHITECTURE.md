# Storage Architecture

**Date:** 2026-02-01
**Status:** Implemented

## Overview

This document describes the storage architecture for the DRLHP (Deep Reinforcement Learning from Human Preferences) project. The system needs to store four main types of data:

1. **Episodes** - Rollouts/trajectories collected from agents acting in environments
2. **Human Preferences** - Pairwise comparisons between episode chunks
3. **Reward Models** - Neural networks trained to predict rewards from preferences
4. **Trained Agents** - RL agents trained using predicted rewards

## Architecture Decision: Hybrid SQLite + Filesystem

### Core Design

- **Single unified database** (SQLite) for all metadata, relationships, and indices
- **Filesystem storage** for large binary data (compressed episodes, model files)
- **Local-first** approach with manual backup capability

### Why This Architecture?

- ✅ **Relational dependencies**: Episodes → Preferences → Reward Models → Agents
- ✅ **Python-native**: `sqlite3` built-in, excellent ecosystem support
- ✅ **Scalable**: Handles 10k-100k+ episodes efficiently
- ✅ **Concurrent access**: Safe parallel reads for PyTorch DataLoader workers
- ✅ **Fast queries**: SQL indices enable complex filtering without loading frames
- ✅ **Easy backup**: Single DB file + organized binary folders
- ✅ **Preserves pixel precision**: No lossy compression on observations

## Directory Structure

```
project_db/
├── metadata.db                 # SQLite database (all metadata & relationships)
├── episodes/
│   ├── ep_00000001.npz        # Compressed numpy arrays per episode
│   ├── ep_00000002.npz
│   └── ...
├── reward_models/
│   ├── reward_model_v001.pkl
│   ├── reward_model_v002.pkl
│   └── ...
└── agents/
    ├── agent_v001.pkl
    ├── agent_v002.pkl
    └── ...
```

## Database Schema

### Episodes Table

Stores metadata for each collected episode, with references to binary data files.

```sql
CREATE TABLE episodes (
    episode_id INTEGER PRIMARY KEY AUTOINCREMENT,
    filepath TEXT NOT NULL,                    -- path to .npz file
    env_name TEXT NOT NULL,
    agent_version TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,

    -- Episode-level metrics (for fast filtering without loading file)
    length INTEGER NOT NULL,
    total_reward REAL,
    is_done BOOLEAN,
    is_truncated BOOLEAN,

    -- Precomputed for efficient chunk queries
    cumulative_rewards BLOB,                   -- pickled numpy array of running sums
    info_flags_json TEXT,                      -- JSON of important flags per timestep

    -- Observation/action space metadata
    obs_shape TEXT,                            -- e.g., "(84,84,1)" or JSON for dict spaces
    action_space_type TEXT,                    -- e.g., "Discrete", "MultiDiscrete"

    metadata_json TEXT                         -- Flexible additional metadata
);

CREATE INDEX idx_env ON episodes(env_name);
CREATE INDEX idx_length ON episodes(length);
CREATE INDEX idx_total_reward ON episodes(total_reward);
CREATE INDEX idx_timestamp ON episodes(timestamp);
CREATE INDEX idx_agent_version ON episodes(agent_version);
```

**Episode NPZ File Format:**
```python
{
    'observations': ndarray,    # shape: (T, H, W, C) or dict of arrays
    'actions': ndarray,         # shape: (T,) for Discrete or (T, n) for MultiDiscrete
    'rewards': ndarray,         # shape: (T,)
    'infos': pickled_list,      # List[Dict] to handle variable info content
    'terminals': ndarray,       # shape: (T,) - done flags
    'truncations': ndarray      # shape: (T,) - truncation flags
}
```

### Preferences Table

Stores pairwise human preferences between episode chunks.

```sql
CREATE TABLE preferences (
    pref_id INTEGER PRIMARY KEY AUTOINCREMENT,

    -- Chunk 1 reference
    episode1_id INTEGER NOT NULL,
    start1 INTEGER NOT NULL,
    end1 INTEGER NOT NULL,

    -- Chunk 2 reference
    episode2_id INTEGER NOT NULL,
    start2 INTEGER NOT NULL,
    end2 INTEGER NOT NULL,

    -- Preference label
    preference REAL NOT NULL,                  -- 0.0 (prefer chunk 2), 0.5 (equal), 1.0 (prefer chunk 1)

    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    is_synthetic BOOLEAN DEFAULT 0,

    FOREIGN KEY (episode1_id) REFERENCES episodes(episode_id),
    FOREIGN KEY (episode2_id) REFERENCES episodes(episode_id)
);

CREATE INDEX idx_timestamp ON preferences(timestamp);
CREATE INDEX idx_episode1 ON preferences(episode1_id);
CREATE INDEX idx_episode2 ON preferences(episode2_id);
```

**Key Design Choice:** Store references to episode chunks (episode_id + start/end indices) rather than duplicating chunk data. This enables:
- Traceability back to original episodes
- Efficient storage (no duplication)
- Easy retrieval of exact same chunks for training

### Reward Models Table

Tracks trained reward predictor models with versioning.

```sql
CREATE TABLE reward_models (
    model_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version TEXT NOT NULL UNIQUE,
    filepath TEXT NOT NULL,                    -- path to .pkl or .pt file

    -- Training metadata
    trained_on_n_prefs INTEGER,
    train_loss REAL,
    val_loss REAL,
    training_date DATETIME DEFAULT CURRENT_TIMESTAMP,

    -- Track which preferences were used for training
    min_pref_id INTEGER,
    max_pref_id INTEGER,

    architecture_json TEXT,                    -- Model architecture details
    hyperparams_json TEXT,                     -- Training hyperparameters
    notes TEXT
);

CREATE INDEX idx_version ON reward_models(version);
CREATE INDEX idx_training_date ON reward_models(training_date);
```

### Agents Table

Tracks RL agents trained with reward models.

```sql
CREATE TABLE agents (
    agent_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version TEXT NOT NULL UNIQUE,
    filepath TEXT NOT NULL,                    -- path to .pkl or .pt file

    reward_model_id INTEGER,                   -- Which reward model was used
    training_episodes INTEGER,
    training_timesteps INTEGER,
    mean_episode_reward REAL,

    training_date DATETIME DEFAULT CURRENT_TIMESTAMP,
    algorithm TEXT,                            -- e.g., "PPO", "A2C", "DQN"
    hyperparams_json TEXT,
    notes TEXT,

    FOREIGN KEY (reward_model_id) REFERENCES reward_models(model_id)
);

CREATE INDEX idx_version ON agents(version);
CREATE INDEX idx_training_date ON agents(training_date);
CREATE INDEX idx_reward_model ON agents(reward_model_id);
```

## Key Design Patterns

### 1. Episode Storage Strategy

**One `.npz` file per episode:**
- Fast individual episode access (no loading entire dataset)
- Parallel-safe reads (critical for PyTorch DataLoader with multiple workers)
- Easy incremental additions
- NumPy's `savez_compressed` provides ~3-10x compression without pixel loss

**Why not alternatives?**
- ❌ Single HDF5 file: Concurrent write/read issues, harder to manage
- ❌ Raw pickle: Larger files, slower I/O
- ❌ Video codecs: Lossy compression, can't recover exact pixels

### 2. Efficient Chunk Extraction

**Challenge:** Need to filter episodes by chunk-level properties (e.g., "chunks with cumulative reward > 5") without loading all frames.

**Solution:** Precompute and store cumulative rewards in the database.

```python
# At episode save time:
cumsum_rewards = np.cumsum(rewards)
cursor.execute("""
    INSERT INTO episodes (filepath, cumulative_rewards, ...)
    VALUES (?, ?, ...)
""", (filepath, pickle.dumps(cumsum_rewards), ...))

# At query time:
def query_chunks(min_length=100, min_chunk_reward=5.0):
    # Step 1: Fast SQL filter on episode-level properties
    episodes = cursor.execute("""
        SELECT episode_id, filepath, cumulative_rewards, length
        FROM episodes
        WHERE length >= ?
    """, (min_length,)).fetchall()

    # Step 2: Check chunk-specific criteria (fast - just unpickling)
    valid_chunks = []
    for ep_id, filepath, cumsum_blob, ep_len in episodes:
        cumsum = pickle.loads(cumsum_blob)

        for start in range(ep_len - min_length):
            end = start + min_length
            chunk_reward = cumsum[end] - cumsum[start]

            if chunk_reward >= min_chunk_reward:
                valid_chunks.append((ep_id, filepath, start, end))

    # Step 3: Load actual frames only when needed
    return valid_chunks
```

### 3. PyTorch DataLoader Integration

```python
class EpisodeChunkDataset(Dataset):
    def __init__(self, db_path, chunk_criteria):
        self.conn = sqlite3.connect(db_path)  # Each worker gets own connection
        self.chunks = query_chunks(**chunk_criteria)

    def __getitem__(self, idx):
        ep_id, filepath, start, end = self.chunks[idx]

        # Thread-safe file read
        data = np.load(filepath)

        # Extract chunk
        obs_chunk = data['observations'][start:end]
        actions_chunk = data['actions'][start:end]
        rewards_chunk = data['rewards'][start:end]

        return obs_chunk, actions_chunk, rewards_chunk

    def __len__(self):
        return len(self.chunks)

# Safe parallel loading
dataloader = DataLoader(dataset, batch_size=32, num_workers=4)
```

### 4. Versioning & Lineage Tracking

The foreign key relationships enable full lineage tracking:

```sql
-- Find all preferences generated from a specific agent's episodes
SELECT p.* FROM preferences p
JOIN episodes e1 ON p.episode1_id = e1.episode_id
WHERE e1.agent_version = 'v3';

-- Find which reward model an agent was trained with
SELECT rm.* FROM agents a
JOIN reward_models rm ON a.reward_model_id = rm.model_id
WHERE a.version = 'agent_v5';

-- Find all agents trained with preferences from a date range
SELECT DISTINCT a.* FROM agents a
JOIN reward_models rm ON a.reward_model_id = rm.model_id
JOIN preferences p ON p.pref_id BETWEEN rm.min_pref_id AND rm.max_pref_id
WHERE p.timestamp BETWEEN '2026-01-01' AND '2026-02-01';
```

## Scalability Estimates

### Storage for 100k episodes × 2000 steps each:

**Assumptions:**
- Observations: 84×84×1 grayscale (typical Atari preprocessing)
- Compression ratio: ~5x with `savez_compressed`

**Breakdown:**
- Raw observations: 84×84×1 × 2000 = 14 MB/episode
- Compressed: ~3 MB/episode
- Actions/rewards/flags: ~16 KB/episode (negligible)
- **Total episodes data: ~300 GB**
- SQLite metadata: ~50 MB

**Query Performance:**
- SQLite handles 100k+ rows easily (<100ms for indexed queries)
- Loading single episode from SSD: ~20-50ms
- Bottleneck is disk I/O for loading frames, not database queries

## Backup Strategy

### Manual Backup
```bash
# Full backup - single command
tar -czf drlhp_backup_$(date +%Y%m%d).tar.gz project_db/

# Selective backup (metadata only, useful for analysis)
cp project_db/metadata.db backups/metadata_$(date +%Y%m%d).db
```

### Cloud Sync (Google Drive, Dropbox, etc.)
```bash
# Using rclone
rclone sync project_db/ gdrive:drlhp_backups/

# Or any cloud storage CLI tool
```

## Multi-Environment Considerations

**Current Design:** Single database stores episodes from multiple environments.

**Filtering:** Use `env_name` column to filter episodes by environment:
```python
cursor.execute("""
    SELECT * FROM episodes
    WHERE env_name = ? AND length >= ?
""", ('Pong', 100))
```

**Future Consideration:** If environments have incompatible observation spaces, add `obs_shape` filtering:
```python
cursor.execute("""
    SELECT * FROM episodes
    WHERE env_name IN ('Pong', 'Breakout')
    AND obs_shape = '(84,84,1)'
    AND length >= ?
""", (100,))
```

**Alternative (if needed later):** Separate databases per observation space type, but single DB is recommended for simplicity and unified tracking.

## Implementation Notes

### Python Libraries
- `sqlite3` - Built-in, for database operations
- `numpy` - For `.npz` file I/O with `np.load()` / `np.savez_compressed()`
- `pickle` - For serializing complex objects (infos, models)
- Optional: `sqlalchemy` - If ORM is preferred over raw SQL

### Concurrency Handling
- **Reads:** Fully parallel-safe (multiple connections, different `.npz` files)
- **Writes:** Use single writer or SQLite's built-in locking (sufficient for this use case)
- **PyTorch workers:** Each worker opens own SQLite connection

### Migration from Current PrefDB
The existing `PrefDB` class stores segments directly. Migration path:
1. Store episodes as they're collected (new workflow)
2. Preferences reference episodes instead of storing segment data
3. Segment deduplication no longer needed (disk space trade-off for simpler design)

## Performance Considerations

### Episode Saving: Synchronous vs Asynchronous

**Current Implementation:** Synchronous (blocking) saves
- `EpisodeRecorderWrapper` saves episodes immediately when terminated/truncated
- Environment blocks during save operation (~100-200ms per episode)

**When Current Approach is Sufficient:**
- Episodes are short (<1000 steps)
- Collection rate is slow (e.g., human-in-the-loop)
- Observation spaces are small-to-medium (84×84×3 images)
- Simplicity and reliability are prioritized

**Estimated Save Times (SSD):**
```
Episode length: 1000 steps
Observation: 84×84×3 uint8
Raw size: ~21MB → Compressed: ~4MB
Save time: ~100-200ms (array conversion + compression + write)
```

**When to Consider Asynchronous Saving:**

Use background thread/process with queue when:
- Running large-scale batch collection (thousands of episodes)
- Episodes are very long (10k+ steps)
- High-resolution observations (>256×256)
- High-frequency parallel collection
- Save time becomes noticeable bottleneck

**Async Implementation Pattern (Future):**

```python
import threading
import queue

class AsyncEpisodeRecorderWrapper(gym.Wrapper):
    def __init__(self, env, storage, ...):
        self.save_queue = queue.Queue(maxsize=100)
        self.save_thread = threading.Thread(target=self._save_worker, daemon=True)
        self.save_thread.start()

    def _save_worker(self):
        """Background thread saves episodes from queue."""
        while True:
            episode_data = self.save_queue.get()
            if episode_data is None:  # Stop signal
                break
            self.storage.save_episode(**episode_data)
            self.save_queue.task_done()

    def _save_episode(self):
        """Queue episode for async save (non-blocking)."""
        episode_data = {...}
        self.save_queue.put(episode_data)

    def close(self):
        """Wait for pending saves before closing."""
        self.save_queue.join()  # Wait for queue to empty
        self.save_queue.put(None)  # Stop signal
        self.save_thread.join()
        super().close()
```

**Trade-offs:**
- **Pro:** Environment never blocks, higher throughput
- **Pro:** Background compression/serialization
- **Con:** Episodes saved out-of-order if multiple finish quickly
- **Con:** Must ensure clean shutdown (`env.close()`) to avoid data loss
- **Con:** Slightly more complex error handling

**Recommendation:** Start with synchronous approach for simplicity. Profile actual collection workload and implement async only if blocking becomes measurable bottleneck.

## Next Steps

1. ✅ Implement database initialization (`episode_storage.py`)
2. ✅ Create episode recorder wrapper (`episode_recorder.py`)
3. ✅ Create trajectory collection script (`collect_trajectories.py`)
4. ✅ Implement preferences table and storage methods
5. ✅ Create human preference collection script (`collect_preferences.py`)
6. ✅ Implement chunk extraction with equal-length constraint
7. 🔲 Create PyTorch Dataset class for training workflows
8. 🔲 Add backup/restore utilities
9. 🔲 Implement reward model training workflow
10. 🔲 Implement agent training workflow

## Implementation Details

### Chunk Extraction (Implemented)

The `extract_random_chunks()` method ensures consistent comparison quality:

```python
# Key implementation detail: All chunks in a batch have the same length
chunk_length = np.random.randint(min_chunk_length, max_chunk_length + 1)

# Then extracts multiple chunks of exactly this length from different episodes
for each chunk needed:
    - Select random episode
    - Check if episode is long enough for chunk_length
    - Select random start position
    - Extract observations[start:end]
```

**Important:** Both chunks in a comparison pair will have identical length, ensuring fair side-by-side video comparison in the GUI.

### Type Safety (Implemented)

NumPy integer types (e.g., `np.int64`) are automatically converted to Python native `int` before passing to SQLite to avoid binary serialization issues:

```python
episode_id = int(np.random.choice(episode_ids))  # Convert to Python int
```

### GUI Implementation (Implemented)

The preference collection GUI uses OpenCV (`cv2`) for:
- Real-time video rendering with precise frame timing
- Efficient image processing and scaling
- Standard computer vision library integration
- Cross-platform keyboard input handling

---

**Document Version:** 2.0
**Last Updated:** 2026-02-01
