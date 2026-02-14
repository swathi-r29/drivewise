"""
DriveWise Utility Functions

This module contains utility functions used throughout the DriveWise system
including logging, file I/O, timestamp formatting, and helper functions.
"""

import os
import json
import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import cv2

from .config import Config


# ==================== LOGGING SETUP ====================

def setup_logging(
    log_file: Optional[str] = None,
    level: str = "INFO"
) -> logging.Logger:
    """
    Set up logging configuration
    
    Args:
        log_file: Path to log file (optional)
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger('DriveWise')
    logger.setLevel(getattr(logging, level.upper()))
    
    # Remove existing handlers
    logger.handlers = []
    
    # Create formatter
    formatter = logging.Formatter(
        Config.LOG_FORMAT,
        datefmt=Config.LOG_DATE_FORMAT
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log_file specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


# ==================== TIMESTAMP FUNCTIONS ====================

def get_timestamp(format_str: str = "%Y%m%d_%H%M%S") -> str:
    """
    Get current timestamp as formatted string
    
    Args:
        format_str: strftime format string
    
    Returns:
        Formatted timestamp string
    """
    return datetime.now().strftime(format_str)


def get_readable_timestamp() -> str:
    """Get human-readable timestamp"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def timestamp_to_datetime(timestamp: float) -> datetime:
    """Convert Unix timestamp to datetime object"""
    return datetime.fromtimestamp(timestamp)


def datetime_to_timestamp(dt: datetime) -> float:
    """Convert datetime object to Unix timestamp"""
    return dt.timestamp()


# ==================== FILE I/O FUNCTIONS ====================

def ensure_dir(directory: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if it doesn't
    
    Args:
        directory: Directory path
    
    Returns:
        Path object for the directory
    """
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Dict[str, Any], filepath: Union[str, Path]) -> None:
    """
    Save data to JSON file
    
    Args:
        data: Dictionary to save
        filepath: Path to JSON file
    """
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)


def load_json(filepath: Union[str, Path]) -> Dict[str, Any]:
    """
    Load data from JSON file
    
    Args:
        filepath: Path to JSON file
    
    Returns:
        Loaded dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def save_pickle(data: Any, filepath: Union[str, Path]) -> None:
    """
    Save data to pickle file
    
    Args:
        data: Data to save
        filepath: Path to pickle file
    """
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(filepath: Union[str, Path]) -> Any:
    """
    Load data from pickle file
    
    Args:
        filepath: Path to pickle file
    
    Returns:
        Loaded data
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def save_numpy(data: np.ndarray, filepath: Union[str, Path]) -> None:
    """
    Save NumPy array to file
    
    Args:
        data: NumPy array
        filepath: Path to .npy file
    """
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    np.save(filepath, data)


def load_numpy(filepath: Union[str, Path]) -> np.ndarray:
    """
    Load NumPy array from file
    
    Args:
        filepath: Path to .npy file
    
    Returns:
        Loaded NumPy array
    """
    return np.load(filepath)


# ==================== IMAGE PROCESSING UTILITIES ====================

def resize_image(
    image: np.ndarray,
    size: tuple = (224, 224),
    interpolation: int = cv2.INTER_LINEAR
) -> np.ndarray:
    """
    Resize image to specified size
    
    Args:
        image: Input image
        size: Target size (width, height)
        interpolation: Interpolation method
    
    Returns:
        Resized image
    """
    return cv2.resize(image, size, interpolation=interpolation)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize image to [0, 1] range
    
    Args:
        image: Input image (0-255)
    
    Returns:
        Normalized image (0-1)
    """
    return image.astype(np.float32) / 255.0


def denormalize_image(image: np.ndarray) -> np.ndarray:
    """
    Denormalize image from [0, 1] to [0, 255]
    
    Args:
        image: Normalized image (0-1)
    
    Returns:
        Denormalized image (0-255)
    """
    return (image * 255).astype(np.uint8)


def draw_text(
    image: np.ndarray,
    text: str,
    position: tuple,
    font_scale: float = 0.6,
    color: tuple = (255, 255, 255),
    thickness: int = 2,
    background: bool = True
) -> np.ndarray:
    """
    Draw text on image with optional background
    
    Args:
        image: Input image
        text: Text to draw
        position: (x, y) position
        font_scale: Font scale
        color: Text color (BGR)
        thickness: Text thickness
        background: Whether to draw background rectangle
    
    Returns:
        Image with text drawn
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    
    x, y = position
    
    # Draw background rectangle
    if background:
        cv2.rectangle(
            image,
            (x, y - text_height - baseline),
            (x + text_width, y + baseline),
            (0, 0, 0),
            -1
        )
    
    # Draw text
    cv2.putText(
        image,
        text,
        (x, y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA
    )
    
    return image


# ==================== DATA VALIDATION ====================

def validate_image(image: np.ndarray) -> bool:
    """
    Validate image array
    
    Args:
        image: Image array
    
    Returns:
        True if valid, False otherwise
    """
    if image is None:
        return False
    if not isinstance(image, np.ndarray):
        return False
    if len(image.shape) not in [2, 3]:
        return False
    if image.size == 0:
        return False
    return True


def validate_sensor_data(data: Dict[str, Any]) -> bool:
    """
    Validate sensor data dictionary
    
    Args:
        data: Sensor data dictionary
    
    Returns:
        True if valid, False otherwise
    """
    required_keys = ['timestamp', 'speed', 'acceleration']
    return all(key in data for key in required_keys)


# ==================== MATHEMATICAL UTILITIES ====================

def calculate_distance(point1: tuple, point2: tuple) -> float:
    """
    Calculate Euclidean distance between two points
    
    Args:
        point1: (x1, y1) or (x1, y1, z1)
        point2: (x2, y2) or (x2, y2, z2)
    
    Returns:
        Euclidean distance
    """
    return np.linalg.norm(np.array(point1) - np.array(point2))


def moving_average(data: List[float], window_size: int = 5) -> List[float]:
    """
    Calculate moving average of data
    
    Args:
        data: Input data list
        window_size: Window size for averaging
    
    Returns:
        Smoothed data
    """
    if len(data) < window_size:
        return data
    
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window_size + 1)
        end = i + 1
        smoothed.append(np.mean(data[start:end]))
    
    return smoothed


def clamp(value: float, min_value: float, max_value: float) -> float:
    """
    Clamp value between min and max
    
    Args:
        value: Input value
        min_value: Minimum value
        max_value: Maximum value
    
    Returns:
        Clamped value
    """
    return max(min_value, min(value, max_value))


def normalize_value(
    value: float,
    min_val: float,
    max_val: float
) -> float:
    """
    Normalize value to [0, 1] range
    
    Args:
        value: Input value
        min_val: Minimum value in range
        max_val: Maximum value in range
    
    Returns:
        Normalized value
    """
    if max_val == min_val:
        return 0.0
    return (value - min_val) / (max_val - min_val)


# ==================== SESSION UTILITIES ====================

def generate_session_id() -> str:
    """Generate unique session ID"""
    return f"session_{get_timestamp()}"


def format_duration(seconds: float) -> str:
    """
    Format duration in seconds to human-readable string
    
    Args:
        seconds: Duration in seconds
    
    Returns:
        Formatted string (e.g., "1h 23m 45s")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if secs > 0 or not parts:
        parts.append(f"{secs}s")
    
    return " ".join(parts)


def format_distance(meters: float) -> str:
    """
    Format distance in meters to human-readable string
    
    Args:
        meters: Distance in meters
    
    Returns:
        Formatted string (e.g., "12.5 km" or "450 m")
    """
    if meters >= 1000:
        return f"{meters / 1000:.1f} km"
    else:
        return f"{int(meters)} m"


# ==================== PERFORMANCE UTILITIES ====================

class FPSCounter:
    """FPS counter for performance monitoring"""
    
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.frame_times = []
        self.last_time = None
    
    def update(self) -> float:
        """Update FPS counter and return current FPS"""
        current_time = datetime.now().timestamp()
        
        if self.last_time is not None:
            frame_time = current_time - self.last_time
            self.frame_times.append(frame_time)
            
            # Keep only last N frames
            if len(self.frame_times) > self.window_size:
                self.frame_times.pop(0)
        
        self.last_time = current_time
        
        if len(self.frame_times) > 0:
            avg_frame_time = np.mean(self.frame_times)
            return 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
        else:
            return 0.0
    
    def reset(self):
        """Reset FPS counter"""
        self.frame_times = []
        self.last_time = None


# ==================== ERROR HANDLING ====================

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safe division with default value for division by zero
    
    Args:
        numerator: Numerator
        denominator: Denominator
        default: Default value if denominator is zero
    
    Returns:
        Result of division or default value
    """
    return numerator / denominator if denominator != 0 else default


def handle_exception(logger: logging.Logger, exception: Exception, context: str = ""):
    """
    Handle exception with logging
    
    Args:
        logger: Logger instance
        exception: Exception object
        context: Context string for error message
    """
    error_msg = f"{context}: {str(exception)}" if context else str(exception)
    logger.error(error_msg, exc_info=True)


# ==================== FILE SYSTEM UTILITIES ====================

def get_file_size(filepath: Union[str, Path]) -> int:
    """Get file size in bytes"""
    return os.path.getsize(filepath)


def get_file_size_mb(filepath: Union[str, Path]) -> float:
    """Get file size in megabytes"""
    return get_file_size(filepath) / (1024 * 1024)


def list_files(
    directory: Union[str, Path],
    extension: Optional[str] = None
) -> List[Path]:
    """
    List all files in directory
    
    Args:
        directory: Directory path
        extension: File extension filter (e.g., '.jpg')
    
    Returns:
        List of file paths
    """
    directory = Path(directory)
    
    if extension:
        return list(directory.glob(f"*{extension}"))
    else:
        return [f for f in directory.iterdir() if f.is_file()]


# ==================== INITIALIZATION ====================

# Create default logger
default_logger = setup_logging(
    log_file=Config.LOGS_DIR / "system_debug.log",
    level=Config.LOG_LEVEL
)
