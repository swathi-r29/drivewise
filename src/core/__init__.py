"""
DriveWise Core Module

This module contains core system components including configuration,
constants, and utility functions.
"""

__version__ = "1.0.0"
__author__ = "DriveWise Team"

from .config import Config
from .constants import (
    BehaviorClass,
    RiskLevel,
    AlertType,
    RoadType,
    WeatherCondition,
    TimeOfDay
)
from .utils import (
    setup_logging,
    get_timestamp,
    ensure_dir,
    save_json,
    load_json
)

__all__ = [
    'Config',
    'BehaviorClass',
    'RiskLevel',
    'AlertType',
    'RoadType',
    'WeatherCondition',
    'TimeOfDay',
    'setup_logging',
    'get_timestamp',
    'ensure_dir',
    'save_json',
    'load_json'
]
