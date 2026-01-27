"""
PyTorch implementation of RewardPredictorNetwork and RewardPredictorEnsemble.
"""

import os
import os.path as osp
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from numpy.testing import assert_equal

from drlhp.utils import RunningStat, batch_iter


class RewardPredictorNetwork(nn.Module):
    """
    Predict the reward that a human would assign to each frame of
    the input trajectory, trained using the human's preferences between
    pairs of trajectories.
    """
    
    def __init__(self, core_network_cls, dropout, batchnorm, obs_shape):
        """
        Args:
            core_network_cls: Class (not instance) of the core network
            dropout: Dropout probability
            batchnorm: Whether to use batch normalization
            obs_shape: Tuple of (height, width, channels)
        """
        super().__init__()
        self.core_network = core_network_cls(batchnorm=batchnorm, dropout=dropout)
        self.obs_shape = obs_shape
        
    def forward(self, s1, s2):
        """
        Forward pass for trajectory pair.
        
        Args:
            s1: Tensor of shape (batch_size, n_frames, h, w, c)
            s2: Tensor of shape (batch_size, n_frames, h, w, c)
            
        Returns:
            r1: Rewards for each frame in s1, shape (batch_size, n_frames)
            r2: Rewards for each frame in s2, shape (batch_size, n_frames)
            rs1: Summed rewards for s1, shape (batch_size,)
            rs2: Summed rewards for s2, shape (batch_size,)
            pred: Predicted preferences, shape (batch_size, 2)
        """
        batch_size = s1.shape[0]
        n_frames = s1.shape[1]
        h, w, c = self.obs_shape
        
        # Reshape to (batch_size * n_frames, h, w, c)
        s1_unrolled = s1.reshape(-1, h, w, c)
        s2_unrolled = s2.reshape(-1, h, w, c)
        
        # Get rewards for each frame
        _r1 = self.core_network(s1_unrolled)  # (batch_size * n_frames,)
        _r2 = self.core_network(s2_unrolled)  # (batch_size * n_frames,)
        
        # Reshape back to (batch_size, n_frames)
        r1 = _r1.reshape(batch_size, n_frames)
        r2 = _r2.reshape(batch_size, n_frames)
        
        # Sum rewards over frames
        rs1 = torch.sum(r1, dim=1)  # (batch_size,)
        rs2 = torch.sum(r2, dim=1)  # (batch_size,)
        
        # Stack and compute softmax for preference prediction
        rs = torch.stack([rs1, rs2], dim=1)  # (batch_size, 2)
        pred = F.softmax(rs, dim=1)  # (batch_size, 2)
        
        return r1, r2, rs1, rs2, pred
    
    def predict_reward(self, s):
        """
        Predict rewards for a single trajectory.
        
        Args:
            s: Tensor of shape (n_frames, h, w, c)
            
        Returns:
            Rewards for each frame, shape (n_frames,)
        """
        with torch.no_grad():
            rewards = self.core_network(s)
        return rewards


class RewardPredictorEnsemble:
    """
    An ensemble of reward predictors and associated helper functions.
    """
    
    def __init__(self,
                 core_network_cls,
                 obs_shape,
                 logger,
                 lr=1e-4,
                 batchnorm=False,
                 dropout=0.0,
                 n_preds=1,
                 log_dir=None,
                 device='cpu'):
        """
        Args:
            core_network_cls: Class of the core network (e.g., NetCNN)
            obs_shape: Tuple of (height, width, channels)
            logger: Logger instance
            lr: Learning rate
            batchnorm: Whether to use batch normalization
            dropout: Dropout probability  
            n_preds: Number of ensemble members
            log_dir: Directory for checkpoints and logs
            device: 'cpu' or 'cuda'
        """
        self.n_preds = n_preds
        self.obs_shape = obs_shape
        self.logger = logger
        self.device = torch.device(device)
        self.lr = lr
        
        # Create ensemble members
        self.networks = []
        self.optimizers = []
        for pred_n in range(n_preds):
            network = RewardPredictorNetwork(
                core_network_cls=core_network_cls,
                dropout=dropout,
                batchnorm=batchnorm,
                obs_shape=obs_shape
            ).to(self.device)
            optimizer = torch.optim.Adam(network.parameters(), lr=lr)
            self.networks.append(network)
            self.optimizers.append(optimizer)
        
        # Setup logging
        self.checkpoint_dir = osp.join(log_dir, 'reward_predictor_checkpoints')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.checkpoint_file = osp.join(self.checkpoint_dir, 'reward_predictor.pt')
        
        self.train_writer = SummaryWriter(
            osp.join(log_dir, 'reward_predictor', 'train'))
        self.test_writer = SummaryWriter(
            osp.join(log_dir, 'reward_predictor', 'test'))
        
        # For tracking training
        self.n_steps = 0
        self.r_norm = RunningStat(shape=(n_preds,))
    
    def init_network(self, load_ckpt_dir=None):
        """Initialize or load network weights."""
        if load_ckpt_dir:
            ckpt_file = osp.join(load_ckpt_dir, 'reward_predictor.pt')
            if not osp.exists(ckpt_file):
                raise FileNotFoundError(
                    f"No reward predictor checkpoint found at '{ckpt_file}'")
            # Use weights_only=False for our own trusted checkpoints
            # (RunningStat and numpy arrays inside cause issues with weights_only=True)
            checkpoint = torch.load(ckpt_file, map_location=self.device, weights_only=False)
            
            for i, (network, optimizer) in enumerate(zip(self.networks, self.optimizers)):
                network.load_state_dict(checkpoint[f'network_{i}'])
                optimizer.load_state_dict(checkpoint[f'optimizer_{i}'])
            
            self.n_steps = checkpoint.get('n_steps', 0)
            self.r_norm = checkpoint.get('r_norm', RunningStat(shape=(self.n_preds,)))
            self.logger.info(f"Loaded reward predictor checkpoint from '{ckpt_file}'")
        else:
            # Networks are already randomly initialized
            pass
    
    def save(self):
        """Save network weights and state."""
        checkpoint = {
            'n_steps': self.n_steps,
            'r_norm': self.r_norm,
        }
        for i, (network, optimizer) in enumerate(zip(self.networks, self.optimizers)):
            checkpoint[f'network_{i}'] = network.state_dict()
            checkpoint[f'optimizer_{i}'] = optimizer.state_dict()
        
        torch.save(checkpoint, self.checkpoint_file)
        self.logger.info(f"Saved reward predictor checkpoint to '{self.checkpoint_file}'")
    
    def raw_rewards(self, obs):
        """
        Return (unnormalized) reward for each frame of a single segment
        from each member of the ensemble.
        
        Args:
            obs: NumPy array of shape (n_steps, h, w, c)
            
        Returns:
            rewards: NumPy array of shape (n_preds, n_steps)
        """
        n_steps = obs.shape[0]
        
        # Convert to tensor
        obs_tensor = torch.from_numpy(obs).float().to(self.device)
        
        # Get rewards from each ensemble member
        rewards_list = []
        for network in self.networks:
            network.eval()
            with torch.no_grad():
                r = network.predict_reward(obs_tensor)
                rewards_list.append(r.cpu().numpy())
        
        rewards = np.array(rewards_list)
        assert_equal(rewards.shape, (self.n_preds, n_steps))
        return rewards
    
    def reward(self, obs):
        """
        Return (normalized) reward for each frame of a single segment.
        
        Args:
            obs: NumPy array of shape (n_steps, h, w, c)
            
        Returns:
            rewards: NumPy array of shape (n_steps,)
        """
        n_steps = obs.shape[0]
        
        # Get unnormalized rewards
        ensemble_rs = self.raw_rewards(obs)
        
        # Normalize rewards
        # Page 4: "We normalized the rewards produced by r^ to have zero mean and
        #          constant standard deviation."
        # Page 15: "...normalize it to have a standard deviation of 0.05"
        # Page 5: "The estimate r^ is defined by independently normalizing each of
        #          these predictors..."
        
        assert_equal(ensemble_rs.shape, (self.n_preds, n_steps))
        ensemble_rs = ensemble_rs.transpose()
        assert_equal(ensemble_rs.shape, (n_steps, self.n_preds))
        
        for ensemble_rs_step in ensemble_rs:
            self.r_norm.push(ensemble_rs_step)
        
        ensemble_rs -= self.r_norm.mean
        ensemble_rs /= (self.r_norm.std + 1e-12)
        ensemble_rs *= 0.05
        ensemble_rs = ensemble_rs.transpose()
        assert_equal(ensemble_rs.shape, (self.n_preds, n_steps))
        
        # "...and then averaging the results."
        rs = np.mean(ensemble_rs, axis=0)
        assert_equal(rs.shape, (n_steps,))
        
        return rs
    
    def preferences(self, s1s, s2s):
        """
        Predict probability of human preferring one segment over another.
        
        Args:
            s1s: NumPy array of shape (batch_size, n_frames, h, w, c)
            s2s: NumPy array of shape (batch_size, n_frames, h, w, c)
            
        Returns:
            preds: List of NumPy arrays, one per ensemble member,
                   each of shape (batch_size, 2)
        """
        s1s_tensor = torch.from_numpy(s1s).float().to(self.device)
        s2s_tensor = torch.from_numpy(s2s).float().to(self.device)
        
        preds = []
        for network in self.networks:
            network.eval()
            with torch.no_grad():
                _, _, _, _, pred = network(s1s_tensor, s2s_tensor)
                preds.append(pred.cpu().numpy())
        
        return preds
    
    def train(self, prefs_train, prefs_val, val_interval):
        """
        Train all ensemble members for one epoch.
        
        Args:
            prefs_train: Training preference database
            prefs_val: Validation preference database  
            val_interval: Steps between validation runs
        """
        start_steps = self.n_steps
        start_time = time.time()
        
        for batch in batch_iter(prefs_train.prefs, batch_size=32, shuffle=True):
            self.train_step(batch, prefs_train)
            self.n_steps += 1
            
            if self.n_steps and self.n_steps % val_interval == 0:
                self.val_step(prefs_val)
        
        end_time = time.time()
        end_steps = self.n_steps
        rate = (end_steps - start_steps) / (end_time - start_time)
        self.train_writer.add_scalar('steps_per_second', rate, self.n_steps)
    
    def train_step(self, batch, prefs_train):
        """
        Perform one training step on a batch.
        
        Args:
            batch: List of (k1, k2, pref) tuples
            prefs_train: Training preference database
        """
        s1s = np.array([prefs_train.segments[k1] for k1, k2, pref in batch])
        s2s = np.array([prefs_train.segments[k2] for k1, k2, pref in batch])
        prefs = np.array([pref for k1, k2, pref in batch])
        
        s1s_tensor = torch.from_numpy(s1s).float().to(self.device)
        s2s_tensor = torch.from_numpy(s2s).float().to(self.device)
        prefs_tensor = torch.from_numpy(prefs).float().to(self.device)
        
        total_loss = 0
        total_accuracy = 0
        
        for i, (network, optimizer) in enumerate(zip(self.networks, self.optimizers)):
            network.train()
            optimizer.zero_grad()
            
            _, _, rs1, rs2, pred = network(s1s_tensor, s2s_tensor)
            
            # Compute loss (cross-entropy)
            rs = torch.stack([rs1, rs2], dim=1)
            loss = F.cross_entropy(rs, prefs_tensor)
            
            # Compute accuracy
            preds_correct = (torch.argmax(prefs_tensor, dim=1) == 
                           torch.argmax(pred, dim=1))
            accuracy = preds_correct.float().mean()
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_accuracy += accuracy.item()
            
            # Log individual network metrics
            self.train_writer.add_scalar(f'loss_{i}', loss.item(), self.n_steps)
            self.train_writer.add_scalar(f'accuracy_{i}', accuracy.item(), self.n_steps)
        
        # Log mean metrics
        mean_loss = total_loss / self.n_preds
        mean_accuracy = total_accuracy / self.n_preds
        self.train_writer.add_scalar('loss_mean', mean_loss, self.n_steps)
        self.train_writer.add_scalar('accuracy_mean', mean_accuracy, self.n_steps)
    
    def val_step(self, prefs_val):
        """
        Perform validation on validation set.
        
        Args:
            prefs_val: Validation preference database
        """
        val_batch_size = 32
        if len(prefs_val) <= val_batch_size:
            batch = prefs_val.prefs
        else:
            idxs = np.random.choice(len(prefs_val.prefs),
                                  val_batch_size,
                                  replace=False)
            batch = [prefs_val.prefs[i] for i in idxs]
        
        s1s = np.array([prefs_val.segments[k1] for k1, k2, pref in batch])
        s2s = np.array([prefs_val.segments[k2] for k1, k2, pref in batch])
        prefs = np.array([pref for k1, k2, pref in batch])
        
        s1s_tensor = torch.from_numpy(s1s).float().to(self.device)
        s2s_tensor = torch.from_numpy(s2s).float().to(self.device)
        prefs_tensor = torch.from_numpy(prefs).float().to(self.device)
        
        total_loss = 0
        total_accuracy = 0
        
        for i, network in enumerate(self.networks):
            network.eval()
            with torch.no_grad():
                _, _, rs1, rs2, pred = network(s1s_tensor, s2s_tensor)
                
                # Compute loss
                rs = torch.stack([rs1, rs2], dim=1)
                loss = F.cross_entropy(rs, prefs_tensor)
                
                # Compute accuracy
                preds_correct = (torch.argmax(prefs_tensor, dim=1) == 
                               torch.argmax(pred, dim=1))
                accuracy = preds_correct.float().mean()
                
                total_loss += loss.item()
                total_accuracy += accuracy.item()
                
                # Log individual network metrics
                self.test_writer.add_scalar(f'loss_{i}', loss.item(), self.n_steps)
                self.test_writer.add_scalar(f'accuracy_{i}', accuracy.item(), self.n_steps)
        
        # Log mean metrics
        mean_loss = total_loss / self.n_preds
        mean_accuracy = total_accuracy / self.n_preds
        self.test_writer.add_scalar('loss_mean', mean_loss, self.n_steps)
        self.test_writer.add_scalar('accuracy_mean', mean_accuracy, self.n_steps)
