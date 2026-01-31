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
                   is_done, is_truncated, obs_shape, action_space_type
            FROM episodes WHERE episode_id = ?
        """, (episode_id,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result is None:
            raise ValueError(f"Episode {episode_id} not found")
        
        filepath, env_name, agent_version, length, total_reward, \
            is_done, is_truncated, obs_shape, action_space_type = result
        
        # Load episode data
        full_path = self.db_root / filepath
        data = np.load(full_path, allow_pickle=True)
        
        # Reconstruct observations
        obs_keys = [k for k in data.keys() if k.startswith('obs_')]
        if obs_keys:
            observations = {k.replace('obs_', ''): data[k] for k in obs_keys}
        else:
            observations = data['observations']
        
        return {
            'episode_id': episode_id,
            'observations': observations,
            'actions': data['actions'],
            'rewards': data['rewards'],
            'terminals': data['terminals'],
            'truncations': data['truncations'],
            'infos': pickle.loads(data['infos'].item()),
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
