"""
Data Loader Module

Loads datasets from disk including:
- State Farm distracted driver images
- UAH-DriveSet sensor data
- US Accidents data
- Drowsiness detection images
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import cv2
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import STATE_FARM_CLASSES
from core.utils import default_logger as logger


class DataLoader:
    """Load datasets from disk"""
    
    def __init__(self):
        self.config = Config()
    
    def load_state_farm_dataset(
        self,
        split: str = 'train',
        limit: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load State Farm distracted driver dataset
        
        Args:
            split: 'train' or 'test'
            limit: Maximum number of images to load (None = all)
        
        Returns:
            Tuple of (images, labels, filenames)
        """
        logger.info(f"Loading State Farm {split} dataset...")
        
        dataset_dir = Config.STATE_FARM_DIR / 'imgs' / split
        
        if not dataset_dir.exists():
            logger.error(f"Dataset directory not found: {dataset_dir}")
            return np.array([]), np.array([]), []
        
        images = []
        labels = []
        filenames = []
        
        # Load images from each class folder
        for class_idx, class_name in enumerate(STATE_FARM_CLASSES):
            class_dir = dataset_dir / class_name
            
            if not class_dir.exists():
                logger.warning(f"Class directory not found: {class_dir}")
                continue
            
            image_files = list(class_dir.glob('*.jpg'))
            
            if limit:
                image_files = image_files[:limit // len(STATE_FARM_CLASSES)]
            
            logger.info(f"  Loading {len(image_files)} images from {class_name}...")
            
            for img_path in tqdm(image_files, desc=f"  {class_name}"):
                # Read image
                img = cv2.imread(str(img_path))
                
                if img is not None:
                    # Resize to target size
                    img = cv2.resize(img, Config.IMG_SIZE)
                    
                    images.append(img)
                    labels.append(class_idx)
                    filenames.append(img_path.name)
        
        images = np.array(images, dtype=np.float32) / 255.0  # Normalize
        labels = np.array(labels, dtype=np.int32)
        
        logger.info(f"✅ Loaded {len(images)} images from State Farm {split} dataset")
        
        return images, labels, filenames
    
    def load_uah_driveset(
        self,
        data_type: str = 'gps'
    ) -> pd.DataFrame:
        """
        Load UAH-DriveSet sensor data
        
        Args:
            data_type: 'gps', 'accelerometer', or 'gyroscope'
        
        Returns:
            DataFrame with sensor data
        """
        logger.info(f"Loading UAH-DriveSet {data_type} data...")
        
        if data_type == 'gps':
            data_dir = Config.UAH_DRIVESET_DIR / 'RAW_GPS'
        elif data_type == 'accelerometer':
            data_dir = Config.UAH_DRIVESET_DIR / 'RAW_ACCELEROMETER'
        elif data_type == 'gyroscope':
            data_dir = Config.UAH_DRIVESET_DIR / 'RAW_GYROSCOPE'
        else:
            raise ValueError(f"Invalid data_type: {data_type}")
        
        if not data_dir.exists():
            logger.error(f"Data directory not found: {data_dir}")
            return pd.DataFrame()
        
        # Load all CSV files in directory
        csv_files = list(data_dir.glob('*.csv'))
        
        if not csv_files:
            logger.warning(f"No CSV files found in {data_dir}")
            return pd.DataFrame()
        
        # Concatenate all files
        dfs = []
        for csv_file in tqdm(csv_files, desc=f"  Loading {data_type} files"):
            try:
                df = pd.read_csv(csv_file)
                dfs.append(df)
            except Exception as e:
                logger.warning(f"Failed to load {csv_file}: {e}")
        
        if dfs:
            combined_df = pd.concat(dfs, ignore_index=True)
            logger.info(f"✅ Loaded {len(combined_df)} {data_type} records")
            return combined_df
        else:
            return pd.DataFrame()
    
    def load_us_accidents(
        self,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Load US Accidents dataset
        
        Args:
            limit: Maximum number of records to load (None = all)
        
        Returns:
            DataFrame with accident data
        """
        logger.info("Loading US Accidents dataset...")
        
        csv_file = Config.US_ACCIDENTS_DIR / 'US_Accidents_March23.csv'
        
        if not csv_file.exists():
            logger.error(f"Dataset file not found: {csv_file}")
            return pd.DataFrame()
        
        try:
            if limit:
                df = pd.read_csv(csv_file, nrows=limit)
            else:
                df = pd.read_csv(csv_file)
            
            logger.info(f"✅ Loaded {len(df)} accident records")
            return df
        except Exception as e:
            logger.error(f"Failed to load US Accidents dataset: {e}")
            return pd.DataFrame()
    
    def load_drowsiness_dataset(
        self,
        category: str = 'all'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load drowsiness detection dataset
        
        Args:
            category: 'open_eyes', 'closed_eyes', 'yawn', or 'all'
        
        Returns:
            Tuple of (images, labels)
        """
        logger.info(f"Loading drowsiness dataset ({category})...")
        
        images = []
        labels = []
        
        categories = {
            'open_eyes': 0,
            'closed_eyes': 1,
            'yawn': 2
        }
        
        if category == 'all':
            load_categories = categories.items()
        else:
            if category not in categories:
                raise ValueError(f"Invalid category: {category}")
            load_categories = [(category, categories[category])]
        
        for cat_name, label in load_categories:
            cat_dir = Config.DROWSINESS_DIR / cat_name
            
            if not cat_dir.exists():
                logger.warning(f"Category directory not found: {cat_dir}")
                continue
            
            image_files = list(cat_dir.glob('*.jpg')) + list(cat_dir.glob('*.png'))
            
            logger.info(f"  Loading {len(image_files)} images from {cat_name}...")
            
            for img_path in tqdm(image_files, desc=f"  {cat_name}"):
                img = cv2.imread(str(img_path))
                
                if img is not None:
                    img = cv2.resize(img, (64, 64))  # Smaller size for eye images
                    images.append(img)
                    labels.append(label)
        
        if images:
            images = np.array(images, dtype=np.float32) / 255.0
            labels = np.array(labels, dtype=np.int32)
            logger.info(f"✅ Loaded {len(images)} drowsiness images")
        else:
            images = np.array([])
            labels = np.array([])
        
        return images, labels
    
    def get_dataset_statistics(self) -> Dict[str, any]:
        """Get statistics about available datasets"""
        stats = {
            'state_farm': {
                'train_images': 0,
                'test_images': 0,
                'classes': len(STATE_FARM_CLASSES)
            },
            'uah_driveset': {
                'gps_records': 0,
                'accel_records': 0,
                'gyro_records': 0
            },
            'us_accidents': {
                'total_records': 0
            },
            'drowsiness': {
                'total_images': 0
            }
        }
        
        # Count State Farm images
        train_dir = Config.STATE_FARM_DIR / 'imgs' / 'train'
        if train_dir.exists():
            stats['state_farm']['train_images'] = sum(
                len(list((train_dir / c).glob('*.jpg')))
                for c in STATE_FARM_CLASSES
                if (train_dir / c).exists()
            )
        
        test_dir = Config.STATE_FARM_DIR / 'imgs' / 'test'
        if test_dir.exists():
            stats['state_farm']['test_images'] = len(list(test_dir.glob('*.jpg')))
        
        # Count UAH-DriveSet records
        for data_type, key in [
            ('RAW_GPS', 'gps_records'),
            ('RAW_ACCELEROMETER', 'accel_records'),
            ('RAW_GYROSCOPE', 'gyro_records')
        ]:
            data_dir = Config.UAH_DRIVESET_DIR / data_type
            if data_dir.exists():
                csv_files = list(data_dir.glob('*.csv'))
                total = 0
                for csv_file in csv_files:
                    try:
                        df = pd.read_csv(csv_file)
                        total += len(df)
                    except:
                        pass
                stats['uah_driveset'][key] = total
        
        # Count US Accidents
        csv_file = Config.US_ACCIDENTS_DIR / 'US_Accidents_March23.csv'
        if csv_file.exists():
            try:
                df = pd.read_csv(csv_file, nrows=1)
                # Get total rows without loading entire file
                import subprocess
                result = subprocess.run(
                    ['powershell', '-Command', f'(Get-Content "{csv_file}" | Measure-Object -Line).Lines'],
                    capture_output=True,
                    text=True
                )
                if result.returncode == 0:
                    stats['us_accidents']['total_records'] = int(result.stdout.strip()) - 1  # -1 for header
            except:
                pass
        
        # Count drowsiness images
        for cat in ['open_eyes', 'closed_eyes', 'yawn']:
            cat_dir = Config.DROWSINESS_DIR / cat
            if cat_dir.exists():
                stats['drowsiness']['total_images'] += len(
                    list(cat_dir.glob('*.jpg')) + list(cat_dir.glob('*.png'))
                )
        
        return stats


# Convenience functions
def load_state_farm(split='train', limit=None):
    """Load State Farm dataset"""
    loader = DataLoader()
    return loader.load_state_farm_dataset(split, limit)


def load_sensor_data(data_type='gps'):
    """Load UAH-DriveSet sensor data"""
    loader = DataLoader()
    return loader.load_uah_driveset(data_type)


def load_accidents(limit=None):
    """Load US Accidents dataset"""
    loader = DataLoader()
    return loader.load_us_accidents(limit)
