"""
Core network which predicts rewards from frames,
for gym-moving-dot and Atari games.
"""

import torch
import torch.nn as nn
from drlhp.nn_layers import ConvLayer, DenseLayer


def get_dot_position(s):
    """
    Estimate the position of the dot in the gym-moving-dot environment.
    
    Args:
        s: Tensor of shape (batch, 84, 84, 4)
    Returns:
        x, y: Position estimates
    """
    # s is (batch, 84, 84, 4)
    s = s[..., -1]  # select last frame; now (batch, 84, 84)
    
    x = torch.sum(s, dim=1)  # now (batch, 84)
    x = torch.argmax(x, dim=1)
    
    y = torch.sum(s, dim=2)
    y = torch.argmax(y, dim=1)
    
    return x, y


class NetMovingDotFeatures(nn.Module):
    """Network for gym-moving-dot environment."""
    
    def __init__(self):
        super().__init__()
        self.d1 = DenseLayer(3, 64, activation='relu')
        self.d2 = DenseLayer(64, 64, activation='relu')
        self.d3 = DenseLayer(64, 64, activation='relu')
        self.d4 = DenseLayer(64, 1, activation=None)
        
    def forward(self, s):
        # Action taken at each time step is encoded in the observations
        a = s[:, 0, 0, -1]
        a = a.float() / 4.0
        
        xc, yc = get_dot_position(s)
        xc = xc.float() / 83.0
        yc = yc.float() / 83.0
        
        x = torch.stack([a, xc, yc], dim=1)
        
        x = self.d1(x)
        x = self.d2(x)
        x = self.d3(x)
        x = self.d4(x)
        x = x[:, 0]
        
        return x


class NetCNN(nn.Module):
    """
    CNN network for Atari games.
    
    Architecture from the paper (Page 15):
    - 4 convolutional layers: 7x7, 5x5, 3x3, 3x3
    - Strides: 3, 2, 1, 1
    - 16 filters each
    - Leaky ReLU (α = 0.01)
    - Fully connected layer: 64 units
    - Output: scalar reward
    """
    
    def __init__(self, batchnorm=False, dropout=0.0):
        super().__init__()
        self.dropout = dropout
        
        # Input: (batch, 4, 84, 84) - channels first for PyTorch
        self.c1 = ConvLayer(4, 16, kernel_size=7, stride=3, 
                           batchnorm=batchnorm, activation='relu')
        self.c2 = ConvLayer(16, 16, kernel_size=5, stride=2,
                           batchnorm=batchnorm, activation='relu')
        self.c3 = ConvLayer(16, 16, kernel_size=3, stride=1,
                           batchnorm=batchnorm, activation='relu')
        self.c4 = ConvLayer(16, 16, kernel_size=3, stride=1,
                           batchnorm=batchnorm, activation='relu')
        
        # Calculate flattened size after convolutions
        # Starting: 84x84
        # After c1 (k=7, s=3): floor((84-7)/3 + 1) = 26
        # After c2 (k=5, s=2): floor((26-5)/2 + 1) = 11
        # After c3 (k=3, s=1): floor((11-3)/1 + 1) = 9
        # After c4 (k=3, s=1): floor((9-3)/1 + 1) = 7
        # Flattened: 16 * 7 * 7 = 784
        self.flatten_size = 16 * 7 * 7
        
        self.d1 = DenseLayer(self.flatten_size, 64, activation='relu')
        self.d2 = DenseLayer(64, 1, activation=None)
        
    def forward(self, s):
        # Input s is (batch, height, width, channels) - need to convert to channels first
        # s shape: (batch, 84, 84, 4)
        x = s.permute(0, 3, 1, 2)  # (batch, 4, 84, 84)
        x = x / 255.0
        
        x = self.c1(x)
        if self.training:
            x = nn.functional.dropout(x, p=self.dropout)
        
        x = self.c2(x)
        if self.training:
            x = nn.functional.dropout(x, p=self.dropout)
        
        x = self.c3(x)
        if self.training:
            x = nn.functional.dropout(x, p=self.dropout)
        
        x = self.c4(x)
        
        # Flatten
        x = x.reshape(x.size(0), -1)
        
        x = self.d1(x)
        x = self.d2(x)
        x = x[:, 0]
        
        return x


# Factory functions to match the old API
def net_moving_dot_features(s, batchnorm, dropout, training, reuse):
    """Compatibility function for old TensorFlow-style API."""
    raise NotImplementedError("Use NetMovingDotFeatures class directly with PyTorch")


def net_cnn(s, batchnorm, dropout, training, reuse):
    """Compatibility function for old TensorFlow-style API."""
    raise NotImplementedError("Use NetCNN class directly with PyTorch")
