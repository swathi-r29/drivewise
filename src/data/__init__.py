"""
DriveWise Data Module

This module contains data handling components including:
- Data loading from datasets
- Data preprocessing and augmentation
- Sensor data parsing
- Simulation engine for real-time sensor replay
"""

__version__ = "1.0.0"

from .data_loader import DataLoader
from .data_preprocessor import DataPreprocessor
from .sensor_parser import SensorParser
from .simulation_engine import SimulationEngine

__all__ = [
    'DataLoader',
    'DataPreprocessor',
    'SensorParser',
    'SimulationEngine'
]
