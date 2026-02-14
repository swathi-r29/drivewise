"""
Sensor Parser Module

Parses UAH-DriveSet sensor data (GPS, accelerometer, gyroscope).
Synchronizes timestamps and prepares data for simulation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import GPS_COLUMNS, ACCELEROMETER_COLUMNS, GYROSCOPE_COLUMNS
from core.utils import default_logger as logger


@dataclass
class SensorData:
    """Unified sensor data structure"""
    timestamp: float
    # GPS data
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    speed: Optional[float] = None  # km/h
    bearing: Optional[float] = None
    # Accelerometer data
    accel_x: Optional[float] = None
    accel_y: Optional[float] = None
    accel_z: Optional[float] = None
    # Gyroscope data
    gyro_x: Optional[float] = None
    gyro_y: Optional[float] = None
    gyro_z: Optional[float] = None


class SensorParser:
    """Parse and synchronize UAH-DriveSet sensor data"""
    
    def __init__(self):
        """Initialize sensor parser"""
        self.gps_data = None
        self.accel_data = None
        self.gyro_data = None
        
        logger.info("✅ Sensor parser initialized")
    
    def parse_gps_file(self, filepath: Path) -> pd.DataFrame:
        """
        Parse GPS CSV file
        
        Args:
            filepath: Path to GPS CSV file
        
        Returns:
            DataFrame with GPS data
        """
        try:
            df = pd.read_csv(filepath)
            
            # Ensure required columns exist
            required_cols = ['timestamp', 'latitude', 'longitude', 'speed']
            if not all(col in df.columns for col in required_cols):
                logger.warning(f"GPS file missing required columns: {filepath}")
                return pd.DataFrame()
            
            # Convert timestamp to float (seconds since epoch)
            if df['timestamp'].dtype == 'object':
                df['timestamp'] = pd.to_datetime(df['timestamp']).astype(int) / 1e9
            
            return df
        
        except Exception as e:
            logger.error(f"Failed to parse GPS file {filepath}: {e}")
            return pd.DataFrame()
    
    def parse_accelerometer_file(self, filepath: Path) -> pd.DataFrame:
        """
        Parse accelerometer CSV file
        
        Args:
            filepath: Path to accelerometer CSV file
        
        Returns:
            DataFrame with accelerometer data
        """
        try:
            df = pd.read_csv(filepath)
            
            # Ensure required columns
            required_cols = ['timestamp', 'accel_x', 'accel_y', 'accel_z']
            if not all(col in df.columns for col in required_cols):
                logger.warning(f"Accelerometer file missing columns: {filepath}")
                return pd.DataFrame()
            
            # Convert timestamp
            if df['timestamp'].dtype == 'object':
                df['timestamp'] = pd.to_datetime(df['timestamp']).astype(int) / 1e9
            
            return df
        
        except Exception as e:
            logger.error(f"Failed to parse accelerometer file {filepath}: {e}")
            return pd.DataFrame()
    
    def parse_gyroscope_file(self, filepath: Path) -> pd.DataFrame:
        """
        Parse gyroscope CSV file
        
        Args:
            filepath: Path to gyroscope CSV file
        
        Returns:
            DataFrame with gyroscope data
        """
        try:
            df = pd.read_csv(filepath)
            
            # Ensure required columns
            required_cols = ['timestamp', 'gyro_x', 'gyro_y', 'gyro_z']
            if not all(col in df.columns for col in required_cols):
                logger.warning(f"Gyroscope file missing columns: {filepath}")
                return pd.DataFrame()
            
            # Convert timestamp
            if df['timestamp'].dtype == 'object':
                df['timestamp'] = pd.to_datetime(df['timestamp']).astype(int) / 1e9
            
            return df
        
        except Exception as e:
            logger.error(f"Failed to parse gyroscope file {filepath}: {e}")
            return pd.DataFrame()
    
    def load_all_sensors(
        self,
        gps_file: Optional[Path] = None,
        accel_file: Optional[Path] = None,
        gyro_file: Optional[Path] = None
    ) -> bool:
        """
        Load all sensor files
        
        Args:
            gps_file: Path to GPS file
            accel_file: Path to accelerometer file
            gyro_file: Path to gyroscope file
        
        Returns:
            True if successful, False otherwise
        """
        success = True
        
        if gps_file and gps_file.exists():
            self.gps_data = self.parse_gps_file(gps_file)
            if self.gps_data.empty:
                success = False
        
        if accel_file and accel_file.exists():
            self.accel_data = self.parse_accelerometer_file(accel_file)
            if self.accel_data.empty:
                success = False
        
        if gyro_file and gyro_file.exists():
            self.gyro_data = self.parse_gyroscope_file(gyro_file)
            if self.gyro_data.empty:
                success = False
        
        return success
    
    def synchronize_sensors(
        self,
        time_tolerance: float = 0.1
    ) -> List[SensorData]:
        """
        Synchronize all sensor data by timestamp
        
        Args:
            time_tolerance: Maximum time difference for synchronization (seconds)
        
        Returns:
            List of synchronized SensorData objects
        """
        if self.gps_data is None or self.gps_data.empty:
            logger.warning("No GPS data loaded")
            return []
        
        synchronized_data = []
        
        # Use GPS timestamps as reference
        for _, gps_row in self.gps_data.iterrows():
            timestamp = gps_row['timestamp']
            
            sensor_point = SensorData(
                timestamp=timestamp,
                latitude=gps_row.get('latitude'),
                longitude=gps_row.get('longitude'),
                speed=gps_row.get('speed'),
                bearing=gps_row.get('bearing')
            )
            
            # Find closest accelerometer reading
            if self.accel_data is not None and not self.accel_data.empty:
                time_diffs = np.abs(self.accel_data['timestamp'] - timestamp)
                closest_idx = time_diffs.idxmin()
                
                if time_diffs[closest_idx] <= time_tolerance:
                    accel_row = self.accel_data.loc[closest_idx]
                    sensor_point.accel_x = accel_row.get('accel_x')
                    sensor_point.accel_y = accel_row.get('accel_y')
                    sensor_point.accel_z = accel_row.get('accel_z')
            
            # Find closest gyroscope reading
            if self.gyro_data is not None and not self.gyro_data.empty:
                time_diffs = np.abs(self.gyro_data['timestamp'] - timestamp)
                closest_idx = time_diffs.idxmin()
                
                if time_diffs[closest_idx] <= time_tolerance:
                    gyro_row = self.gyro_data.loc[closest_idx]
                    sensor_point.gyro_x = gyro_row.get('gyro_x')
                    sensor_point.gyro_y = gyro_row.get('gyro_y')
                    sensor_point.gyro_z = gyro_row.get('gyro_z')
            
            synchronized_data.append(sensor_point)
        
        logger.info(f"✅ Synchronized {len(synchronized_data)} sensor data points")
        
        return synchronized_data
    
    def calculate_acceleration(
        self,
        synchronized_data: List[SensorData]
    ) -> List[float]:
        """
        Calculate acceleration from speed changes
        
        Args:
            synchronized_data: List of synchronized sensor data
        
        Returns:
            List of acceleration values (m/s²)
        """
        accelerations = []
        
        for i in range(1, len(synchronized_data)):
            prev = synchronized_data[i-1]
            curr = synchronized_data[i]
            
            if prev.speed is not None and curr.speed is not None:
                # Convert km/h to m/s
                v1 = prev.speed / 3.6
                v2 = curr.speed / 3.6
                
                # Calculate time difference
                dt = curr.timestamp - prev.timestamp
                
                if dt > 0:
                    # Calculate acceleration (m/s²)
                    accel = (v2 - v1) / dt
                    accelerations.append(accel)
                else:
                    accelerations.append(0.0)
            else:
                accelerations.append(0.0)
        
        # First point has no acceleration
        accelerations.insert(0, 0.0)
        
        return accelerations
    
    def detect_harsh_events(
        self,
        synchronized_data: List[SensorData]
    ) -> Dict[str, List[int]]:
        """
        Detect harsh braking and acceleration events
        
        Args:
            synchronized_data: List of synchronized sensor data
        
        Returns:
            Dictionary with indices of harsh events
        """
        accelerations = self.calculate_acceleration(synchronized_data)
        
        harsh_braking = []
        harsh_acceleration = []
        
        for i, accel in enumerate(accelerations):
            if accel < Config.HARSH_BRAKING_THRESHOLD:
                harsh_braking.append(i)
            elif accel > Config.HARSH_ACCELERATION_THRESHOLD:
                harsh_acceleration.append(i)
        
        return {
            'harsh_braking': harsh_braking,
            'harsh_acceleration': harsh_acceleration
        }


# Convenience function
def parse_sensor_files(
    gps_file: Path,
    accel_file: Optional[Path] = None,
    gyro_file: Optional[Path] = None
) -> List[SensorData]:
    """
    Parse and synchronize sensor files
    
    Args:
        gps_file: Path to GPS file
        accel_file: Path to accelerometer file
        gyro_file: Path to gyroscope file
    
    Returns:
        List of synchronized SensorData
    """
    parser = SensorParser()
    parser.load_all_sensors(gps_file, accel_file, gyro_file)
    return parser.synchronize_sensors()
