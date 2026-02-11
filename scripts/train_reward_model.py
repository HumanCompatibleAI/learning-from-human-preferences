#!/usr/bin/env python3
"""
Script to train a reward model from human preferences stored in the database.

Usage:
    python scripts/reward_model_training.py --db-path project_db --epochs 50
"""

import argparse
import sys
import os
import pickle
import json
from pathlib import Path
from datetime import datetime

# Add parent directory to path to import local modules
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from drlhp.episode_storage import EpisodeStorage
from drlhp.reward_predictor_core_network import NetCNN


class PreferenceDataset(Dataset):
    """
    PyTorch Dataset for loading preference pairs from the database.
    """
    
    def __init__(self, storage, preference_ids, obs_shape):
        """
        Args:
            storage: EpisodeStorage instance
            preference_ids: List of preference IDs to use
            obs_shape: Shape of observations (H, W, C)
        """
        self.storage = storage
        self.preference_ids = preference_ids
        self.obs_shape = obs_shape
        self.db_path = storage.db_path
        
    def __len__(self):
        return len(self.preference_ids)
    
    def __getitem__(self, idx):
        """
        Returns:
            chunk1: Observations from first chunk (T, H, W, C)
            chunk2: Observations from second chunk (T, H, W, C)
            preference: Label (0.0 = prefer chunk2, 0.5 = equal, 1.0 = prefer chunk1)
        """
        pref_id = self.preference_ids[idx]
        
        # Load preference from database (need new connection per worker)
        import sqlite3
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT episode1_id, start1, end1, episode2_id, start2, end2, preference
            FROM preferences WHERE pref_id = ?
        """, (pref_id,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result is None:
            raise ValueError(f"Preference {pref_id} not found")
        
        ep1_id, start1, end1, ep2_id, start2, end2, preference = result
        
        # Load chunks
        chunk1_obs = self._load_chunk(ep1_id, start1, end1)
        chunk2_obs = self._load_chunk(ep2_id, start2, end2)
        
        # Convert preference to one-hot encoding
        # preference: 1.0 = prefer chunk1 -> [1, 0]
        # preference: 0.0 = prefer chunk2 -> [0, 1]
        # preference: 0.5 = equal -> [0.5, 0.5]
        pref_label = np.array([preference, 1.0 - preference], dtype=np.float32)
        
        return chunk1_obs, chunk2_obs, pref_label
    
    def _load_chunk(self, episode_id, start, end):
        """Load a chunk of observations from an episode."""
        episode_data = self.storage.load_episode(episode_id)
        observations = episode_data['observations']
        
        # Handle dict observation spaces (extract 'frame' key or first available)
        if isinstance(observations, dict):
            if 'frame' in observations:
                observations = observations['frame']
            else:
                observations = list(observations.values())[0]
        
        # Extract chunk
        chunk = observations[start:end]
        
        # Ensure float32 type
        chunk = chunk.astype(np.float32)
        
        return chunk


class RewardPredictor(nn.Module):
    """
    Reward predictor network that takes two trajectory chunks and predicts
    which one a human would prefer.
    """
    
    def __init__(self, core_network, obs_shape):
        """
        Args:
            core_network: Core network class (e.g., NetCNN)
            obs_shape: Tuple of (height, width, channels)
        """
        super().__init__()
        self.core_network = core_network
        self.obs_shape = obs_shape
    
    def forward(self, chunk1, chunk2):
        """
        Args:
            chunk1: Tensor of shape (batch_size, T, H, W, C)
            chunk2: Tensor of shape (batch_size, T, H, W, C)
        
        Returns:
            logits: Tensor of shape (batch_size, 2) for preference prediction
        """
        batch_size = chunk1.shape[0]
        T = chunk1.shape[1]
        
        # Flatten batch and time dimensions
        chunk1_flat = chunk1.reshape(batch_size * T, *self.obs_shape)
        chunk2_flat = chunk2.reshape(batch_size * T, *self.obs_shape)
        
        # Get per-frame rewards
        rewards1_flat = self.core_network(chunk1_flat)  # (batch_size * T,)
        rewards2_flat = self.core_network(chunk2_flat)  # (batch_size * T,)
        
        # Reshape back to (batch_size, T)
        rewards1 = rewards1_flat.reshape(batch_size, T)
        rewards2 = rewards2_flat.reshape(batch_size, T)
        
        # Sum rewards over time
        sum_rewards1 = torch.sum(rewards1, dim=1)  # (batch_size,)
        sum_rewards2 = torch.sum(rewards2, dim=1)  # (batch_size,)
        
        # Stack into logits for cross-entropy
        logits = torch.stack([sum_rewards1, sum_rewards2], dim=1)  # (batch_size, 2)
        
        return logits


def collate_fn(batch):
    """Custom collate function to handle variable-length sequences."""
    chunks1, chunks2, prefs = zip(*batch)
    
    # Stack into tensors
    chunks1 = torch.from_numpy(np.stack(chunks1, axis=0))
    chunks2 = torch.from_numpy(np.stack(chunks2, axis=0))
    prefs = torch.from_numpy(np.stack(prefs, axis=0))
    
    return chunks1, chunks2, prefs


def train_epoch(model, dataloader, optimizer, device, writer, epoch, global_step):
    """Train for one epoch."""
    model.train()
    
    total_loss = 0.0
    total_accuracy = 0.0
    num_batches = 0
    
    for batch_idx, (chunk1, chunk2, pref_label) in enumerate(dataloader):
        # Move to device
        chunk1 = chunk1.to(device)
        chunk2 = chunk2.to(device)
        pref_label = pref_label.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(chunk1, chunk2)
        
        # Compute cross-entropy loss
        loss = F.cross_entropy(logits, pref_label)
        
        # Compute accuracy
        pred_probs = F.softmax(logits, dim=1)
        pred_choice = torch.argmax(pred_probs, dim=1)
        target_choice = torch.argmax(pref_label, dim=1)
        accuracy = (pred_choice == target_choice).float().mean()
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Accumulate metrics
        total_loss += loss.item()
        total_accuracy += accuracy.item()
        num_batches += 1
        
        # Log to tensorboard
        writer.add_scalar('train/loss_step', loss.item(), global_step)
        writer.add_scalar('train/accuracy_step', accuracy.item(), global_step)
        global_step += 1
    
    # Compute epoch averages
    avg_loss = total_loss / num_batches
    avg_accuracy = total_accuracy / num_batches
    
    # Log epoch averages
    writer.add_scalar('train/loss_epoch', avg_loss, epoch)
    writer.add_scalar('train/accuracy_epoch', avg_accuracy, epoch)
    
    return avg_loss, avg_accuracy, global_step


def validate(model, dataloader, device, writer, epoch):
    """Validate the model."""
    model.eval()
    
    total_loss = 0.0
    total_accuracy = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for chunk1, chunk2, pref_label in dataloader:
            # Move to device
            chunk1 = chunk1.to(device)
            chunk2 = chunk2.to(device)
            pref_label = pref_label.to(device)
            
            # Forward pass
            logits = model(chunk1, chunk2)
            
            # Compute loss
            loss = F.cross_entropy(logits, pref_label)
            
            # Compute accuracy
            pred_probs = F.softmax(logits, dim=1)
            pred_choice = torch.argmax(pred_probs, dim=1)
            target_choice = torch.argmax(pref_label, dim=1)
            accuracy = (pred_choice == target_choice).float().mean()
            
            # Accumulate metrics
            total_loss += loss.item()
            total_accuracy += accuracy.item()
            num_batches += 1
    
    # Compute averages
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    avg_accuracy = total_accuracy / num_batches if num_batches > 0 else 0.0
    
    # Log to tensorboard
    writer.add_scalar('val/loss', avg_loss, epoch)
    writer.add_scalar('val/accuracy', avg_accuracy, epoch)
    
    return avg_loss, avg_accuracy


def save_model_to_db(storage, model, train_loss, val_loss, num_prefs, 
                     min_pref_id, max_pref_id, hyperparams, version=None):
    """
    Save trained model to database according to STORAGE_ARCHITECTURE.md.
    
    Args:
        storage: EpisodeStorage instance
        model: Trained PyTorch model
        train_loss: Final training loss
        val_loss: Final validation loss
        num_prefs: Number of preferences used for training
        min_pref_id: Minimum preference ID used
        max_pref_id: Maximum preference ID used
        hyperparams: Dictionary of hyperparameters
        version: Optional version string (auto-generated if None)
    
    Returns:
        model_id: ID of saved model in database
    """
    import sqlite3
    
    # Create reward_models directory if it doesn't exist
    models_dir = storage.db_root / "reward_models"
    models_dir.mkdir(exist_ok=True)
    
    # Connect to database and create table if needed
    conn = sqlite3.connect(storage.db_path)
    cursor = conn.cursor()
    
    # Create reward_models table if it doesn't exist
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reward_models (
            model_id INTEGER PRIMARY KEY AUTOINCREMENT,
            version TEXT NOT NULL UNIQUE,
            filepath TEXT NOT NULL,
            trained_on_n_prefs INTEGER,
            train_loss REAL,
            val_loss REAL,
            training_date DATETIME DEFAULT CURRENT_TIMESTAMP,
            min_pref_id INTEGER,
            max_pref_id INTEGER,
            architecture_json TEXT,
            hyperparams_json TEXT,
            notes TEXT
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_version ON reward_models(version)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_training_date ON reward_models(training_date)")
    
    # Generate version if not provided
    if version is None:
        cursor.execute("SELECT MAX(model_id) FROM reward_models")
        result = cursor.fetchone()[0]
        next_id = (result + 1) if result is not None else 1
        version = f"v{next_id:03d}"
    
    # Create filepath
    filepath = f"reward_models/reward_model_{version}.pt"
    full_path = storage.db_root / filepath
    
    # Save model state dict
    torch.save({
        'model_state_dict': model.state_dict(),
        'hyperparams': hyperparams,
        'obs_shape': model.obs_shape
    }, full_path)
    
    # Prepare architecture info
    architecture_info = {
        'type': 'RewardPredictor',
        'core_network': 'NetCNN',
        'obs_shape': list(model.obs_shape)
    }
    
    # Insert into database
    cursor.execute("""
        INSERT INTO reward_models (
            version, filepath, trained_on_n_prefs, train_loss, val_loss,
            training_date, min_pref_id, max_pref_id,
            architecture_json, hyperparams_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        version, filepath, num_prefs, train_loss, val_loss,
        datetime.now().isoformat(), min_pref_id, max_pref_id,
        json.dumps(architecture_info), json.dumps(hyperparams)
    ))
    
    model_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    return model_id, version


def main():
    parser = argparse.ArgumentParser(
        description="Train reward model from human preferences"
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="project_db",
        help="Path to database root directory (default: project_db)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training (default: 32)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)"
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Fraction of data to use for validation (default: 0.2)"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="Dropout probability (default: 0.0)"
    )
    parser.add_argument(
        "--batchnorm",
        action="store_true",
        help="Use batch normalization"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use for training (default: cuda if available, else cpu)"
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="drlhp_logs/reward_model",
        help="Directory for tensorboard logs (default: drlhp_logs/reward_model)"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of dataloader workers (default: 4)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default=None,
        help="Model version name (default: auto-generated)"
    )
    parser.add_argument(
        "--exclude-equal-prefs",
        action="store_true",
        help="Exclude preferences that are equal (0.5) - only use clear preferences (0.0 or 1.0)"
    )
    
    args = parser.parse_args()
    
    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    print("=" * 70)
    print("REWARD MODEL TRAINING")
    print("=" * 70)
    print()
    
    # Initialize storage
    print(f"Loading database from: {args.db_path}")
    storage = EpisodeStorage(db_root=args.db_path)
    
    # Get preference statistics
    pref_stats = storage.get_preference_stats()
    print(f"\nPreference statistics:")
    print(f"  Total preferences: {pref_stats['total_prefs']}")
    print(f"  Human preferences: {pref_stats['human_prefs']}")
    print(f"  Synthetic preferences: {pref_stats['synthetic_prefs']}")
    print()
    
    if pref_stats['total_prefs'] == 0:
        print("ERROR: No preferences found in database!")
        print("Please collect preferences first using scripts/human_preference.py")
        return
    
    # Load all preference IDs (with optional filtering)
    import sqlite3
    conn = sqlite3.connect(storage.db_path)
    cursor = conn.cursor()
    
    if args.exclude_equal_prefs:
        # Only load preferences that are 0.0 or 1.0 (exclude 0.5)
        cursor.execute("""
            SELECT pref_id FROM preferences 
            WHERE preference IN (0.0, 1.0)
            ORDER BY pref_id
        """)
        print("Filtering: Excluding equal preferences (0.5)")
    else:
        cursor.execute("SELECT pref_id FROM preferences ORDER BY pref_id")
    
    all_pref_ids = [row[0] for row in cursor.fetchall()]
    conn.close()
    
    if len(all_pref_ids) == 0:
        print("ERROR: No preferences found after filtering!")
        if args.exclude_equal_prefs:
            print("Try without --exclude-equal-prefs flag")
        return
    
    min_pref_id = min(all_pref_ids)
    max_pref_id = max(all_pref_ids)
    
    # Split into train and validation
    num_prefs = len(all_pref_ids)
    num_val = int(num_prefs * args.val_split)
    num_train = num_prefs - num_val
    
    # Shuffle and split
    np.random.shuffle(all_pref_ids)
    train_pref_ids = all_pref_ids[:num_train]
    val_pref_ids = all_pref_ids[num_train:]
    
    print(f"Data split:")
    if args.exclude_equal_prefs:
        print(f"  Filtered preferences (0.0 or 1.0 only): {num_prefs}")
        print(f"  Excluded equal preferences (0.5): {pref_stats['total_prefs'] - num_prefs}")
    print(f"  Training preferences: {num_train}")
    print(f"  Validation preferences: {num_val}")
    print()
    
    # Determine observation shape from first preference
    first_pref_id = all_pref_ids[0]
    conn = sqlite3.connect(storage.db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT episode1_id, start1, end1
        FROM preferences WHERE pref_id = ?
    """, (first_pref_id,))
    ep_id, start, end = cursor.fetchone()
    conn.close()
    
    episode_data = storage.load_episode(ep_id)
    observations = episode_data['observations']
    if isinstance(observations, dict):
        if 'frame' in observations:
            observations = observations['frame']
        else:
            observations = list(observations.values())[0]
    
    obs_shape = observations.shape[1:]  # (H, W, C)
    print(f"Observation shape: {obs_shape}")
    print()
    
    # Create datasets
    print("Creating datasets...")
    train_dataset = PreferenceDataset(storage, train_pref_ids, obs_shape)
    val_dataset = PreferenceDataset(storage, val_pref_ids, obs_shape)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )
    
    # Create model
    print("Creating model...")
    device = torch.device(args.device)
    core_network = NetCNN(batchnorm=args.batchnorm, dropout=args.dropout)
    model = RewardPredictor(core_network, obs_shape)
    model = model.to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    print()
    
    # Create optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Setup tensorboard
    log_dir = Path(args.log_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    train_writer = SummaryWriter(log_dir / "train")
    val_writer = SummaryWriter(log_dir / "val")
    
    print(f"Tensorboard logs: {log_dir}")
    print(f"  Run: tensorboard --logdir={log_dir.parent}")
    print()
    
    # Save hyperparameters
    hyperparams = {
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'dropout': args.dropout,
        'batchnorm': args.batchnorm,
        'val_split': args.val_split,
        'seed': args.seed,
        'device': args.device,
        'exclude_equal_prefs': args.exclude_equal_prefs,
        'num_train_prefs': num_train,
        'num_val_prefs': num_val
    }
    
    # Log hyperparameters to tensorboard
    hparam_dict = {f'hp/{k}': v for k, v in hyperparams.items() if isinstance(v, (int, float, bool))}
    train_writer.add_hparams(hparam_dict, {})
    
    # Training loop
    print("=" * 70)
    print("TRAINING")
    print("=" * 70)
    print()
    
    best_val_loss = float('inf')
    best_model_state = None
    best_train_loss = None
    best_epoch = 0
    global_step = 0
    
    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        print("-" * 70)
        
        # Train
        train_loss, train_acc, global_step = train_epoch(
            model, train_loader, optimizer, device, train_writer, epoch, global_step
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, device, val_writer, epoch)
        
        # Print metrics
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_train_loss = train_loss
            best_epoch = epoch
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"  *** New best validation loss! ***")
        
        print()
    
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print()
    
    # Restore best model
    if best_model_state is not None:
        print(f"Restoring best model from epoch {best_epoch}")
        model.load_state_dict(best_model_state)
        print(f"  Best Val Loss: {best_val_loss:.4f}")
        print()
    
    # Save best model to database
    print("Saving model to database...")
    model_id, version = save_model_to_db(
        storage=storage,
        model=model,
        train_loss=best_train_loss,
        val_loss=best_val_loss,
        num_prefs=num_prefs,
        min_pref_id=min_pref_id,
        max_pref_id=max_pref_id,
        hyperparams=hyperparams,
        version=args.model_version
    )
    
    print(f"Model saved:")
    print(f"  Model ID: {model_id}")
    print(f"  Version: {version}")
    print(f"  Best Epoch: {best_epoch}")
    print(f"  Train Loss: {best_train_loss:.4f}")
    print(f"  Val Loss: {best_val_loss:.4f}")
    print()
    
    # Close tensorboard writers
    train_writer.close()
    val_writer.close()
    
    print("Done!")


if __name__ == "__main__":
    main()
