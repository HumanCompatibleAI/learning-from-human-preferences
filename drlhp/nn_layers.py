import torch
import torch.nn as nn

"""
PyTorch layers integrating batchnorm in the right place.
"""


class ConvLayer(nn.Module):
    """Conv2d layer with optional batch normalization and activation."""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride, 
                 batchnorm=False, activation='relu'):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        self.batchnorm = nn.BatchNorm2d(out_channels) if batchnorm else None
        self.activation = activation
        
    def forward(self, x):
        x = self.conv(x)
        if self.batchnorm is not None:
            x = self.batchnorm(x)
        if self.activation == 'relu':
            x = nn.functional.leaky_relu(x, negative_slope=0.01)
        elif self.activation is not None:
            raise Exception(f"Unknown activation for conv_layer: {self.activation}")
        return x


class DenseLayer(nn.Module):
    """Linear layer with optional activation."""
    
    def __init__(self, in_features, out_features, activation=None):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.activation = activation
        
    def forward(self, x):
        x = self.linear(x)
        if self.activation == 'relu':
            x = nn.functional.leaky_relu(x, negative_slope=0.01)
        elif self.activation is not None:
            raise Exception(f"Unknown activation for dense_layer: {self.activation}")
        return x
