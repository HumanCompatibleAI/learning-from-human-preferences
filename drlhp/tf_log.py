"""
TensorBoard logging wrapper (PyTorch-compatible).
"""
import os
from torch.utils.tensorboard import SummaryWriter


class TBLogger:
    """
    Simple TensorBoard logging wrapper.
    """
    
    def __init__(self):
        self.writer = None
        self.step_counters = {}
        self._enabled = True
    
    def set_dir(self, log_dir):
        """Set the logging directory for TensorBoard."""
        if log_dir:
            try:
                os.makedirs(log_dir, exist_ok=True)
                self.writer = SummaryWriter(log_dir)
                self._enabled = True
            except Exception as e:
                # If we can't create writer (e.g., wrong process context), disable logging
                self._enabled = False
    
    def tflog(self, key, value, step=None):
        """
        Log a scalar value to TensorBoard.
        
        Args:
            key: Name of the metric
            value: Value to log
            step: Optional step counter. If not provided, auto-increments per key.
        """
        if not self._enabled or self.writer is None:
            return
        
        try:
            # Auto-increment step counter for each key if not provided
            if step is None:
                if key not in self.step_counters:
                    self.step_counters[key] = 0
                step = self.step_counters[key]
                self.step_counters[key] += 1
            
            self.writer.add_scalar(key, value, step)
            self.writer.flush()
        except (ValueError, RuntimeError, AttributeError):
            # Silently fail if called from wrong context
            pass


# Global logger instance to mimic easy_tf_log behavior
_logger = TBLogger()


def set_dir(log_dir):
    """Set the logging directory."""
    _logger.set_dir(log_dir)


def tflog(key, value, step=None):
    """Log a scalar value."""
    _logger.tflog(key, value, step)
