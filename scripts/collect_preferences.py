#!/usr/bin/env python3
"""
Script to collect human preferences between episode chunks.

Usage:
    python scripts/human_preference.py --min-duration 5 --max-duration 10 --db-path project_db
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path to import local modules
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import cv2
from drlhp.episode_storage import EpisodeStorage


def get_automatic_preference(storage, episode1_id, start1, end1, episode2_id, start2, end2):
    """
    Automatically determine preference based on cumulative rewards.
    
    Args:
        storage: EpisodeStorage instance
        episode1_id: ID of first episode
        start1: Start index of first chunk
        end1: End index of first chunk
        episode2_id: ID of second episode
        start2: Start index of second chunk
        end2: End index of second chunk
        
    Returns:
        dict with 'preference' (1.0/0.0/0.5), 'reward1', 'reward2'
    """
    # Load cumulative rewards for both episodes
    ep1_data = storage.load_episode_data(episode1_id)
    ep2_data = storage.load_episode_data(episode2_id)
    
    cum_rewards1 = ep1_data['cumulative_rewards']
    cum_rewards2 = ep2_data['cumulative_rewards']
    
    # Calculate reward delta for each chunk
    # Delta = cumulative_reward[end] - cumulative_reward[start]
    reward_delta1 = cum_rewards1[end1] - cum_rewards1[start1]
    reward_delta2 = cum_rewards2[end2] - cum_rewards2[start2]
    
    # Determine preference
    if reward_delta1 > reward_delta2:
        preference = 1.0  # Prefer chunk 1 (left)
    elif reward_delta2 > reward_delta1:
        preference = 0.0  # Prefer chunk 2 (right)
    else:
        preference = 0.5  # Equal
    
    return {
        'preference': preference,
        'reward1': reward_delta1,
        'reward2': reward_delta2
    }


class PreferenceGUI:
    """GUI for displaying episode chunks and collecting preferences using OpenCV."""
    
    def __init__(self, scale=4, fps=10):
        """
        Initialize the preference GUI.
        
        Args:
            scale: Scale factor for displaying frames (default: 4x)
            fps: Frames per second for video playback (default: 10)
        """
        self.scale = scale
        self.fps = fps
        self.frame_delay = int(1000 / fps)  # milliseconds per frame
        
        # Colors (BGR format for OpenCV)
        self.BG_COLOR = (35, 30, 30)
        self.TEXT_COLOR = (220, 220, 220)
        self.HIGHLIGHT_COLOR = (255, 180, 100)
        self.BORDER_COLOR = (65, 60, 60)
        self.LABEL_BG = (50, 45, 45)
        
        self.window_name = "Human Preference Collection"
        self.running = True
        
    def prepare_frames(self, observations):
        """
        Prepare frames for display from observations.
        
        Args:
            observations: numpy array or dict of arrays
            
        Returns:
            List of numpy arrays in BGR format ready for cv2.imshow
        """
        # Extract frame data
        if isinstance(observations, dict):
            key = 'frame' if 'frame' in observations else list(observations.keys())[0]
            frames = observations[key]
        else:
            frames = observations
        
        processed_frames = []
        for frame in frames:
            # Handle different frame formats
            if len(frame.shape) == 2:
                # Grayscale (H, W) -> BGR
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif len(frame.shape) == 3 and frame.shape[2] == 1:
                # Grayscale (H, W, 1) -> BGR
                frame_bgr = cv2.cvtColor(frame.squeeze(), cv2.COLOR_GRAY2BGR)
            elif len(frame.shape) == 3 and frame.shape[2] == 3:
                # RGB (H, W, 3) -> BGR
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            else:
                raise ValueError(f"Unsupported frame shape: {frame.shape}")
            
            # Normalize to 0-255 if needed
            if frame_bgr.max() <= 1.0:
                frame_bgr = (frame_bgr * 255).astype(np.uint8)
            else:
                frame_bgr = frame_bgr.astype(np.uint8)
            
            # Scale up for visibility
            h, w = frame_bgr.shape[:2]
            scaled_frame = cv2.resize(
                frame_bgr,
                (w * self.scale, h * self.scale),
                interpolation=cv2.INTER_NEAREST
            )
            
            processed_frames.append(scaled_frame)
        
        return processed_frames
    
    def create_display_frame(self, left_frame, right_frame, chunk1_info, chunk2_info, frame_idx, total_frames):
        """
        Create the complete display frame with both videos, labels, and instructions.
        
        Args:
            left_frame: Left video frame (BGR)
            right_frame: Right video frame (BGR)
            chunk1_info: Info dict for left chunk
            chunk2_info: Info dict for right chunk
            frame_idx: Current frame index
            total_frames: Total number of frames
            
        Returns:
            Complete display frame as numpy array
        """
        h, w = left_frame.shape[:2]
        
        # Create border/gap between videos
        gap_width = 20
        gap = np.full((h, gap_width, 3), self.BORDER_COLOR, dtype=np.uint8)
        
        # Combine left and right frames with gap
        video_row = np.hstack([left_frame, gap, right_frame])
        
        # Create header with labels
        header_height = 60
        header = np.full((header_height, video_row.shape[1], 3), self.LABEL_BG, dtype=np.uint8)
        
        # Add "LEFT" and "RIGHT" labels
        left_label_x = w // 2 - 40
        right_label_x = w + gap_width + w // 2 - 50
        cv2.putText(header, "LEFT", (left_label_x, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, self.HIGHLIGHT_COLOR, 2, cv2.LINE_AA)
        cv2.putText(header, "RIGHT", (right_label_x, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, self.HIGHLIGHT_COLOR, 2, cv2.LINE_AA)
        
        # Create footer with instructions and info
        footer_height = 140
        footer = np.full((footer_height, video_row.shape[1], 3), self.BG_COLOR, dtype=np.uint8)
        
        # Add title
        cv2.putText(footer, "Which sequence is better?", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.TEXT_COLOR, 2, cv2.LINE_AA)
        
        # Add instructions
        instructions = "LEFT Arrow: Left better  |  RIGHT Arrow: Right better  |  DOWN: Equal  |  UP: Skip  |  ESC: Quit"
        cv2.putText(footer, instructions, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.TEXT_COLOR, 1, cv2.LINE_AA)
        
        # Add chunk info
        info1 = f"Left:  Ep {chunk1_info['episode_id']}, frames {chunk1_info['start']}-{chunk1_info['end']} ({chunk1_info['length']} frames)"
        info2 = f"Right: Ep {chunk2_info['episode_id']}, frames {chunk2_info['start']}-{chunk2_info['end']} ({chunk2_info['length']} frames)"
        cv2.putText(footer, info1, (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.TEXT_COLOR, 1, cv2.LINE_AA)
        cv2.putText(footer, info2, (10, 115),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.TEXT_COLOR, 1, cv2.LINE_AA)
        
        # Add frame counter
        counter_text = f"Frame: {frame_idx + 1}/{total_frames}"
        cv2.putText(footer, counter_text, (video_row.shape[1] - 150, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.HIGHLIGHT_COLOR, 1, cv2.LINE_AA)
        
        # Stack all components
        display_frame = np.vstack([header, video_row, footer])
        
        return display_frame
    
    def show_comparison(self, chunk1_obs, chunk2_obs, chunk1_info, chunk2_info):
        """
        Display two chunks side by side and collect user preference.
        
        Args:
            chunk1_obs: observations for chunk 1
            chunk2_obs: observations for chunk 2
            chunk1_info: info dict for chunk 1 (episode_id, start, end, length)
            chunk2_info: info dict for chunk 2
            
        Returns:
            float: 1.0 for left, 0.0 for right, 0.5 for equal, None for skip
        """
        # Prepare frames
        frames1 = self.prepare_frames(chunk1_obs)
        frames2 = self.prepare_frames(chunk2_obs)
        
        # Create window
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        
        # Animation state
        frame_idx = 0
        preference = None
        
        while self.running and preference is None:
            # Create display frame
            display_frame = self.create_display_frame(
                frames1[frame_idx],
                frames2[frame_idx],
                chunk1_info,
                chunk2_info,
                frame_idx,
                len(frames1)
            )
            
            # Show frame
            cv2.imshow(self.window_name, display_frame)
            
            # Wait and check for key press
            key = cv2.waitKey(self.frame_delay) & 0xFF
            
            # Handle key presses
            if key == 81 or key == 2:  # Left arrow (different codes on different systems)
                preference = 1.0
            elif key == 83 or key == 3:  # Right arrow
                preference = 0.0
            elif key == 84 or key == 1:  # Down arrow
                preference = 0.5
            elif key == 82 or key == 0:  # Up arrow
                preference = None
                break  # Skip, continue to next
            elif key == 27:  # ESC
                preference = None
                self.running = False
                break
            
            # Advance to next frame (loop)
            frame_idx = (frame_idx + 1) % len(frames1)
        
        return preference
    
    def close(self):
        """Close the GUI."""
        cv2.destroyAllWindows()


def collect_preferences(
    num_preferences: int,
    min_duration: int,
    max_duration: int = None,
    db_path: str = "project_db",
    env_name: str = None,
    scale: int = 4,
    fps: int = 10,
    auto: bool = False
):
    """
    Collect human preferences between episode chunks.
    
    Args:
        num_preferences: Number of preferences to collect
        min_duration: Minimum duration of chunks in timesteps
        max_duration: Maximum duration of chunks (None = same as min)
        db_path: Path to database root directory
        env_name: Environment name filter (None = all environments)
        scale: Scale factor for frame display
        fps: Frames per second for video playback
        auto: If True, automatically generate preferences based on cumulative rewards
    """
    print(f"Initializing episode storage at: {db_path}")
    storage = EpisodeStorage(db_root=db_path)
    
    # Print initial stats
    episode_stats = storage.get_stats()
    pref_stats = storage.get_preference_stats()
    
    print(f"\nDatabase statistics:")
    print(f"  Episodes: {episode_stats['total_episodes']}")
    print(f"  Total steps: {episode_stats['total_steps']}")
    print(f"  Existing preferences: {pref_stats['total_prefs']} "
          f"({pref_stats['human_prefs']} human, {pref_stats['synthetic_prefs']} synthetic)")
    print()
    
    if episode_stats['total_episodes'] == 0:
        print("ERROR: No episodes found in database. Please collect episodes first.")
        return
    
    if auto:
        print("Running in AUTOMATIC mode - preferences will be based on cumulative rewards")
        input("Press Enter to start generating preferences...")
        gui = None
    else:
        input("Press Enter to start collecting preferences...")
        # Initialize GUI
        gui = PreferenceGUI(scale=scale, fps=fps)
    
    collected = 0
    skipped = 0
    
    try:
        while collected < num_preferences and (auto or gui.running):
            try:
                # Extract two random chunks
                chunks = storage.extract_random_chunks(
                    min_chunk_length=min_duration,
                    max_chunk_length=max_duration,
                    num_chunks=2,
                    env_name=env_name
                    # min_episode_length defaults to min_chunk_length, which is correct
                )
                
                chunk1_id, chunk1_start, chunk1_end, chunk1_obs = chunks[0]
                chunk2_id, chunk2_start, chunk2_end, chunk2_obs = chunks[1]
                
                # Get length of chunks
                if isinstance(chunk1_obs, dict):
                    key = 'frame' if 'frame' in chunk1_obs else list(chunk1_obs.keys())[0]
                    len1 = len(chunk1_obs[key])
                    len2 = len(chunk2_obs[key])
                else:
                    len1 = len(chunk1_obs)
                    len2 = len(chunk2_obs)
                
                # Prepare chunk info
                chunk1_info = {
                    'episode_id': chunk1_id,
                    'start': chunk1_start,
                    'end': chunk1_end,
                    'length': len1
                }
                chunk2_info = {
                    'episode_id': chunk2_id,
                    'start': chunk2_start,
                    'end': chunk2_end,
                    'length': len2
                }
                
                # Get preference (either from GUI or automatic)
                if auto:
                    print(f"\nGenerating automatic preference {collected + 1}/{num_preferences}...")
                    preference = get_automatic_preference(
                        storage, chunk1_id, chunk1_start, chunk1_end,
                        chunk2_id, chunk2_start, chunk2_end
                    )
                    print(f"  Chunk 1 (Ep {chunk1_id}, {chunk1_start}-{chunk1_end}): reward delta = {preference['reward1']:.4f}")
                    print(f"  Chunk 2 (Ep {chunk2_id}, {chunk2_start}-{chunk2_end}): reward delta = {preference['reward2']:.4f}")
                    preference = preference['preference']
                else:
                    print(f"\nShowing comparison {collected + 1}/{num_preferences}...")
                    preference = gui.show_comparison(chunk1_obs, chunk2_obs, chunk1_info, chunk2_info)
                
                if preference is not None:
                    # Save preference to database
                    pref_id = storage.save_preference(
                        episode1_id=chunk1_id,
                        start1=chunk1_start,
                        end1=chunk1_end,
                        episode2_id=chunk2_id,
                        start2=chunk2_start,
                        end2=chunk2_end,
                        preference=preference,
                        is_synthetic=auto
                    )
                    
                    if preference == 1.0:
                        choice_str = "LEFT"
                    elif preference == 0.0:
                        choice_str = "RIGHT"
                    else:
                        choice_str = "EQUAL"
                    
                    print(f"✓ Preference saved (ID: {pref_id}): {choice_str}")
                    collected += 1
                else:
                    print("○ Comparison skipped")
                    skipped += 1
                    
            except Exception as e:
                print(f"\n✗ Error: {e}")
                import traceback
                traceback.print_exc()
                break
        
    finally:
        if gui:
            gui.close()
    
    # Final statistics
    print("\n" + "=" * 70)
    print("✓ Collection complete!")
    print("=" * 70)
    print(f"\nSummary:")
    print(f"  Preferences collected: {collected}")
    print(f"  Comparisons skipped: {skipped}")
    print(f"  Total comparisons shown: {collected + skipped}")
    print()
    
    # Updated stats
    pref_stats = storage.get_preference_stats()
    print(f"Total preferences in database: {pref_stats['total_prefs']}")
    print(f"  Human: {pref_stats['human_prefs']}")
    print(f"  Synthetic: {pref_stats['synthetic_prefs']}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Collect human preferences between episode chunks"
    )
    parser.add_argument(
        "--num-preferences",
        type=int,
        default=10,
        help="Number of preferences to collect (default: 10)"
    )
    parser.add_argument(
        "--min-duration",
        type=int,
        default=5,
        help="Minimum duration of chunks in timesteps (default: 5)"
    )
    parser.add_argument(
        "--max-duration",
        type=int,
        default=None,
        help="Maximum duration of chunks in timesteps (default: same as min-duration)"
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="project_db",
        help="Path to database root directory (default: project_db)"
    )
    parser.add_argument(
        "--env-name",
        type=str,
        default=None,
        help="Filter episodes by environment name (default: None, use all)"
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=4,
        help="Scale factor for frame display (default: 4)"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Frames per second for video playback (default: 10)"
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Automatically generate preferences based on cumulative rewards instead of GUI"
    )
    
    args = parser.parse_args()
    
    collect_preferences(
        num_preferences=args.num_preferences,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        db_path=args.db_path,
        env_name=args.env_name,
        scale=args.scale,
        fps=args.fps,
        auto=args.auto
    )


if __name__ == "__main__":
    main()
