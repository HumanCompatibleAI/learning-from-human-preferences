import sqlite3
import pickle
import json
import os
from datetime import datetime
from pathlib import Path
import numpy as np
from typing import Dict, List, Any, Optional, Tuple


class EpisodeStorage:
    """
    Manages storage of episodes in SQLite + filesystem hybrid architecture.
    """

    def __init__(self, db_root: str = "project_db"):
        """
        Initialize episode storage system.

        Args:
            db_root: Root directory for database and episode files
        """
        self.db_root = Path(db_root)
        self.db_path = self.db_root / "metadata.db"
        self.episodes_dir = self.db_root / "episodes"

        # Create directories
        self.db_root.mkdir(parents=True, exist_ok=True)
        self.episodes_dir.mkdir(parents=True, exist_ok=True)

        # Initialize database
        self._init_db()

    def _init_db(self):
        """Initialize SQLite database with schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Create episodes table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id INTEGER PRIMARY KEY AUTOINCREMENT,
                filepath TEXT NOT NULL,
                env_name TEXT NOT NULL,
                agent_version TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,

                length INTEGER NOT NULL,
                total_reward REAL,
                is_done BOOLEAN,
                is_truncated BOOLEAN,

                cumulative_rewards BLOB,
                info_flags_json TEXT,

                obs_shape TEXT,
                action_space_type TEXT,

                metadata_json TEXT
            )
        """)

        # Create indices
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_env ON episodes(env_name)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_length ON episodes(length)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_total_reward ON episodes(total_reward)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON episodes(timestamp)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_agent_version ON episodes(agent_version)")

        # Create preferences table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS preferences (
                pref_id INTEGER PRIMARY KEY AUTOINCREMENT,

                episode1_id INTEGER NOT NULL,
                start1 INTEGER NOT NULL,
                end1 INTEGER NOT NULL,

                episode2_id INTEGER NOT NULL,
                start2 INTEGER NOT NULL,
                end2 INTEGER NOT NULL,

                preference REAL NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                is_synthetic BOOLEAN DEFAULT 0,

                FOREIGN KEY (episode1_id) REFERENCES episodes(episode_id),
                FOREIGN KEY (episode2_id) REFERENCES episodes(episode_id)
            )
        """)

        # Create indices for preferences
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_pref_timestamp ON preferences(timestamp)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_pref_episode1 ON preferences(episode1_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_pref_episode2 ON preferences(episode2_id)")

        conn.commit()
        conn.close()

    def save_episode(
        self,
        observations: Any,
        actions: np.ndarray,
        rewards: np.ndarray,
        terminals: np.ndarray,
        truncations: np.ndarray,
        infos: List[Dict],
        env_name: str,
        agent_version: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> int:
        """
        Save an episode to storage.

        Args:
            observations: Episode observations (can be array or dict of arrays)
            actions: Actions taken (T,)
            rewards: Rewards received (T,)
            terminals: Terminal flags (T,)
            truncations: Truncation flags (T,)
            infos: List of info dicts per timestep
            env_name: Name of environment
            agent_version: Version/identifier of agent
            metadata: Additional metadata to store

        Returns:
            episode_id: ID of saved episode
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get next episode ID
        cursor.execute("SELECT MAX(episode_id) FROM episodes")
        result = cursor.fetchone()[0]
        episode_id = (result + 1) if result is not None else 1

        # Create filepath
        filepath = f"episodes/ep_{episode_id:08d}.npz"
        full_path = self.db_root / filepath

        # Prepare data for .npz file
        save_dict = {
            'actions': actions,
            'rewards': rewards,
            'terminals': terminals,
            'truncations': truncations,
            'infos': pickle.dumps(infos)
        }

        # Handle observations (could be dict or array)
        if isinstance(observations, dict):
            for key, value in observations.items():
                save_dict[f'obs_{key}'] = value
            obs_shape = json.dumps({k: v.shape for k, v in observations.items()})
        else:
            save_dict['observations'] = observations
            obs_shape = str(observations.shape)

        # Save episode data to .npz file
        np.savez_compressed(full_path, **save_dict)

        # Compute metadata for database
        length = len(rewards)
        total_reward = float(np.sum(rewards))
        is_done = bool(terminals[-1]) if len(terminals) > 0 else False
        is_truncated = bool(truncations[-1]) if len(truncations) > 0 else False

        # Precompute cumulative rewards for efficient chunk queries
        cumulative_rewards = np.cumsum(rewards)
        cumulative_rewards_blob = pickle.dumps(cumulative_rewards)

        # Extract important info flags (example: extract is_white_episode if present)
        info_flags = {}
        if infos and len(infos) > 0:
            # Collect all unique keys from infos
            for info in infos:
                for key in info.keys():
                    if key not in info_flags:
                        info_flags[key] = []
                    info_flags[key].append(info.get(key))
        info_flags_json = json.dumps(info_flags)

        # Determine action space type
        if len(actions.shape) == 1:
            action_space_type = "Discrete"
        else:
            action_space_type = "MultiDiscrete"

        # Prepare metadata JSON
        metadata_json = json.dumps(metadata) if metadata else None

        # Insert into database
        cursor.execute("""
            INSERT INTO episodes (
                episode_id, filepath, env_name, agent_version, timestamp,
                length, total_reward, is_done, is_truncated,
                cumulative_rewards, info_flags_json,
                obs_shape, action_space_type, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            episode_id, filepath, env_name, agent_version, datetime.now().isoformat(),
            length, total_reward, is_done, is_truncated,
            cumulative_rewards_blob, info_flags_json,
            obs_shape, action_space_type, metadata_json
        ))

        conn.commit()
        conn.close()

        return episode_id

    def load_episode(self, episode_id: int) -> Dict[str, Any]:
        """
        Load an episode from storage.

        Args:
            episode_id: ID of episode to load

        Returns:
            Dictionary containing episode data and metadata
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get episode metadata
        cursor.execute("""
            SELECT filepath, env_name, agent_version, length, total_reward,
                   is_done, is_truncated, obs_shape, action_space_type, cumulative_rewards
            FROM episodes WHERE episode_id = ?
        """, (episode_id,))

        result = cursor.fetchone()
        conn.close()

        if result is None:
            raise ValueError(f"Episode {episode_id} not found")

        filepath, env_name, agent_version, length, total_reward, \
            is_done, is_truncated, obs_shape, action_space_type, cumulative_rewards_blob = result

        # Load episode data
        full_path = self.db_root / filepath
        data = np.load(full_path, allow_pickle=True)

        # Reconstruct observations
        obs_keys = [k for k in data.keys() if k.startswith('obs_')]
        if obs_keys:
            observations = {k.replace('obs_', ''): data[k] for k in obs_keys}
        else:
            observations = data['observations']

        # Unpickle cumulative rewards
        cumulative_rewards = pickle.loads(cumulative_rewards_blob)

        return {
            'episode_id': episode_id,
            'observations': observations,
            'actions': data['actions'],
            'rewards': data['rewards'],
            'terminals': data['terminals'],
            'truncations': data['truncations'],
            'infos': pickle.loads(data['infos'].item()),
            'cumulative_rewards': cumulative_rewards,
            'env_name': env_name,
            'agent_version': agent_version,
            'length': length,
            'total_reward': total_reward,
            'is_done': is_done,
            'is_truncated': is_truncated
        }

    def query_episodes(
        self,
        env_name: Optional[str] = None,
        min_length: Optional[int] = None,
        max_length: Optional[int] = None,
        min_total_reward: Optional[float] = None,
        max_total_reward: Optional[float] = None,
        agent_version: Optional[str] = None,
        limit: Optional[int] = None
    ) -> List[int]:
        """
        Query episodes by criteria.

        Returns:
            List of episode IDs matching criteria
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = "SELECT episode_id FROM episodes WHERE 1=1"
        params = []

        if env_name is not None:
            query += " AND env_name = ?"
            params.append(env_name)

        if min_length is not None:
            query += " AND length >= ?"
            params.append(min_length)

        if max_length is not None:
            query += " AND length <= ?"
            params.append(max_length)

        if min_total_reward is not None:
            query += " AND total_reward >= ?"
            params.append(min_total_reward)

        if max_total_reward is not None:
            query += " AND total_reward <= ?"
            params.append(max_total_reward)

        if agent_version is not None:
            query += " AND agent_version = ?"
            params.append(agent_version)

        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        cursor.execute(query, params)
        results = cursor.fetchall()
        conn.close()

        return [r[0] for r in results]

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about stored episodes."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                COUNT(*) as total_episodes,
                SUM(length) as total_steps,
                AVG(length) as avg_length,
                AVG(total_reward) as avg_reward,
                MIN(timestamp) as first_episode,
                MAX(timestamp) as last_episode
            FROM episodes
        """)

        result = cursor.fetchone()
        conn.close()

        return {
            'total_episodes': result[0],
            'total_steps': result[1],
            'avg_length': result[2],
            'avg_reward': result[3],
            'first_episode': result[4],
            'last_episode': result[5]
        }

    def extract_random_chunks(
        self,
        min_chunk_length: int,
        max_chunk_length: Optional[int] = None,
        num_chunks: int = 2,
        env_name: Optional[str] = None,
        min_episode_length: Optional[int] = None
    ) -> List[Tuple[int, int, int, np.ndarray]]:
        """
        Extract random chunks from episodes.

        Args:
            min_chunk_length: Minimum length of extracted chunks
            max_chunk_length: Maximum length of extracted chunks (if None, equals min_chunk_length)
            num_chunks: Number of chunks to extract
            env_name: Filter episodes by environment name
            min_episode_length: Minimum episode length to consider (if None, uses min_chunk_length)

        Returns:
            List of tuples (episode_id, start, end, observations) for each chunk
        """
        if max_chunk_length is None:
            max_chunk_length = min_chunk_length

        # Query eligible episodes - only need episodes at least as long as the minimum chunk
        if min_episode_length is None:
            min_episode_length = min_chunk_length

        episode_ids = self.query_episodes(
            env_name=env_name,
            min_length=min_episode_length
        )

        if len(episode_ids) == 0:
            # Get database stats for helpful error message
            stats = self.get_stats()
            avg_length = stats['avg_length'] if stats['avg_length'] else 0
            error_msg = (
                f"No episodes found matching criteria:\n"
                f"  - Required minimum episode length: {min_episode_length}\n"
                f"  - Environment filter: {env_name if env_name else 'None (all environments)'}\n"
                f"\nDatabase contains:\n"
                f"  - Total episodes: {stats['total_episodes']}\n"
                f"  - Average episode length: {avg_length:.1f}\n"
            )

            # If filtering by env, show what's available
            if env_name:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                cursor.execute("SELECT DISTINCT env_name FROM episodes")
                available_envs = [row[0] for row in cursor.fetchall()]
                conn.close()
                error_msg += f"  - Available environments: {', '.join(available_envs) if available_envs else 'None'}\n"

            raise ValueError(error_msg)

        chunks = []
        max_attempts = num_chunks * 10
        attempts = 0

        # Pick a single chunk length for all chunks in this batch
        chunk_length = np.random.randint(min_chunk_length, max_chunk_length + 1)

        while len(chunks) < num_chunks and attempts < max_attempts:
            attempts += 1

            # Randomly select an episode
            episode_id = int(np.random.choice(episode_ids))  # Convert to Python int

            # Load episode metadata
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                "SELECT length, filepath FROM episodes WHERE episode_id = ?",
                (episode_id,)
            )
            result = cursor.fetchone()
            conn.close()

            if result is None:
                continue

            episode_length, filepath = result

            # Check if episode is long enough for this chunk length
            if episode_length < chunk_length:
                continue

            max_start = episode_length - chunk_length - 1 # 0-based indexing
            start = np.random.randint(0, max_start + 1)
            end = start + chunk_length  # end is exclusive

            # Load the chunk observations
            full_path = self.db_root / filepath
            data = np.load(full_path, allow_pickle=True)

            # Extract observations for this chunk
            obs_keys = [k for k in data.keys() if k.startswith('obs_')]
            if obs_keys:
                # Dict observation space
                observations = {k.replace('obs_', ''): data[k][start:end] for k in obs_keys}
            else:
                # Array observation space
                observations = data['observations'][start:end]

            chunks.append((episode_id, start, end, observations))

        if len(chunks) < num_chunks:
            error_msg = (
                f"Could only extract {len(chunks)} chunks after {max_attempts} attempts.\n"
                f"Requirements:\n"
                f"  - Requested chunks: {num_chunks}\n"
                f"  - Chunk length range: {min_chunk_length}-{max_chunk_length}\n"
                f"  - Eligible episodes found: {len(episode_ids)}\n"
                f"\nThis could mean:\n"
                f"  - Episodes are too short for the requested chunk length\n"
                f"  - Not enough diverse episodes in the database\n"
                f"  - Try reducing --min-duration or --max-duration\n"
                f"  - Try collecting more episodes first"
            )
            raise ValueError(error_msg)

        return chunks

    def save_preference(
        self,
        episode1_id: int,
        start1: int,
        end1: int,
        episode2_id: int,
        start2: int,
        end2: int,
        preference: float,
        is_synthetic: bool = False
    ) -> int:
        """
        Save a human preference comparison between two episode chunks.

        Args:
            episode1_id: Episode ID of first chunk
            start1: Start index of first chunk
            end1: End index of first chunk
            episode2_id: Episode ID of second chunk
            start2: Start index of second chunk
            end2: End index of second chunk
            preference: Preference value (0.0 = prefer chunk 2, 0.5 = equal, 1.0 = prefer chunk 1)
            is_synthetic: Whether this is a synthetic preference

        Returns:
            pref_id: ID of saved preference
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO preferences (
                episode1_id, start1, end1,
                episode2_id, start2, end2,
                preference, timestamp, is_synthetic
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            episode1_id, start1, end1,
            episode2_id, start2, end2,
            preference, datetime.now().isoformat(), is_synthetic
        ))

        pref_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return pref_id

    def get_preference_stats(self) -> Dict[str, Any]:
        """Get statistics about stored preferences."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                COUNT(*) as total_prefs,
                SUM(CASE WHEN is_synthetic = 1 THEN 1 ELSE 0 END) as synthetic_prefs,
                SUM(CASE WHEN is_synthetic = 0 THEN 1 ELSE 0 END) as human_prefs,
                MIN(timestamp) as first_pref,
                MAX(timestamp) as last_pref
            FROM preferences
        """)

        result = cursor.fetchone()
        conn.close()

        return {
            'total_prefs': result[0] if result[0] else 0,
            'synthetic_prefs': result[1] if result[1] else 0,
            'human_prefs': result[2] if result[2] else 0,
            'first_pref': result[3],
            'last_pref': result[4]
        }
