"""
TensorFlow 2.x compatible logging wrapper to replace easy_tf_log.
"""
import os
import tensorflow as tf


class TFLogger:
    """
    Simple TensorFlow 2.x logging wrapper that mimics easy_tf_log API.
    """
    
    def __init__(self):
        self.writer = None
        self.step_counters = {}
    
    def set_dir(self, log_dir):
        """Set the logging directory for TensorBoard."""
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.writer = tf.summary.create_file_writer(log_dir)
    
    def tflog(self, key, value, step=None):
        """
        Log a scalar value to TensorBoard.
        
        Args:
            key: Name of the metric
            value: Value to log
            step: Optional step counter. If not provided, auto-increments per key.
        """
        if self.writer is None:
            return
        
        # Auto-increment step counter for each key if not provided
        if step is None:
            if key not in self.step_counters:
                self.step_counters[key] = 0
            step = self.step_counters[key]
            self.step_counters[key] += 1
        
        with self.writer.as_default():
            tf.summary.scalar(key, value, step=step)
            self.writer.flush()


# Global logger instance to mimic easy_tf_log behavior
_logger = TFLogger()


def set_dir(log_dir):
    """Set the logging directory."""
    _logger.set_dir(log_dir)


def tflog(key, value, step=None):
    """Log a scalar value."""
    _logger.tflog(key, value, step)
