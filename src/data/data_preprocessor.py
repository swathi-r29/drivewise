"""
Data Preprocessor Module

Handles data preprocessing for model training.
"""

import numpy as np
from typing import Tuple

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.utils import default_logger as logger


class DataPreprocessor:
    """
    Data preprocessing for training
    
    Handles normalization, augmentation setup, etc.
    """
    
    def __init__(self):
        """Initialize preprocessor"""
        logger.info("Data preprocessor initialized")
    
    def normalize_images(self, images: np.ndarray) -> np.ndarray:
        """
        Normalize images to [0, 1] range
        
        Args:
            images: Input images
        
        Returns:
            Normalized images
        """
        return images.astype('float32') / 255.0
    
    def preprocess_for_mobilenet(self, images: np.ndarray) -> np.ndarray:
        """
        Preprocess images for MobileNet
        
        Args:
            images: Input images
        
        Returns:
            Preprocessed images
        """
        # MobileNet expects images in [-1, 1] range
        images = images.astype('float32')
        images = (images / 127.5) - 1.0
        return images
