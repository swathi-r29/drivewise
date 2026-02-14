"""
Simulation Engine Module

Replays sensor data in real-time for vehicle dynamics simulation.
Generates synthetic scenarios and provides real-time data stream.
"""

import time
import numpy as np
from pathlib import Path
from typing import Optional, Generator, List
from dataclasses import dataclass
import random

import sys
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import RoadType, WeatherCondition
from core.utils import default_logger as logger

from .sensor_parser import SensorData, SensorParser


@dataclass
class SimulationState:
    """Current simulation state"""
    timestamp: float
    sensor_data: SensorData
    road_type: RoadType
    weather: WeatherCondition
    speed_limit: int  # km/h


class SimulationEngine:
    """
    Real-time sensor data simulation engine
    
    Replays UAH-DriveSet sensor sequences or generates synthetic scenarios
    """
    
    def __init__(
        self,
        replay_speed: float = 1.0,
        loop: bool = False
    ):
        """
        Initialize simulation engine
        
        Args:
            replay_speed: Speed multiplier (1.0 = real-time, 2.0 = 2x speed)
            loop: Whether to loop the simulation
        """
        self.replay_speed = replay_speed
        self.loop = loop
        
        self.sensor_data: List[SensorData] = []
        self.current_index = 0
        self.start_time = None
        self.paused = False
        
        logger.info(f"✅ Simulation engine initialized (speed: {replay_speed}x)")
    
    def load_sensor_sequence(
        self,
        gps_file: Path,
        accel_file: Optional[Path] = None,
        gyro_file: Optional[Path] = None
    ):
        """
        Load sensor sequence from files
        
        Args:
            gps_file: Path to GPS file
            accel_file: Path to accelerometer file
            gyro_file: Path to gyroscope file
        """
        logger.info("Loading sensor sequence...")
        
        parser = SensorParser()
        parser.load_all_sensors(gps_file, accel_file, gyro_file)
        self.sensor_data = parser.synchronize_sensors()
        
        logger.info(f"✅ Loaded {len(self.sensor_data)} sensor data points")
    
    def load_default_scenario(self, scenario: str = 'highway'):
        """
        Load a pre-defined driving scenario
        
        Args:
            scenario: Scenario name ('highway', 'city', 'aggressive', 'drowsy')
        """
        # Try to load from simulation directory
        scenario_file = Config.DATA_SIMULATION_DIR / f"{scenario}_drive.csv"
        
        if scenario_file.exists():
            parser = SensorParser()
            self.sensor_data = parser.parse_gps_file(scenario_file)
            logger.info(f"✅ Loaded {scenario} scenario")
        else:
            # Generate synthetic scenario
            logger.warning(f"Scenario file not found, generating synthetic {scenario} data")
            self.sensor_data = self._generate_synthetic_scenario(scenario)
    
    def _generate_synthetic_scenario(
        self,
        scenario: str,
        duration: int = 300  # 5 minutes
    ) -> List[SensorData]:
        """
        Generate synthetic sensor data for testing
        
        Args:
            scenario: Scenario type
            duration: Duration in seconds
        
        Returns:
            List of synthetic SensorData
        """
        data = []
        current_time = time.time()
        
        # Scenario parameters
        if scenario == 'highway':
            base_speed = 100  # km/h
            speed_variation = 10
        elif scenario == 'city':
            base_speed = 50
            speed_variation = 15
        elif scenario == 'aggressive':
            base_speed = 80
            speed_variation = 30
        else:  # drowsy
            base_speed = 60
            speed_variation = 5
        
        # Generate data points (10 Hz)
        for i in range(duration * 10):
            timestamp = current_time + (i / 10.0)
            
            # Add some randomness
            speed = base_speed + random.uniform(-speed_variation, speed_variation)
            speed = max(0, speed)  # No negative speed
            
            # Simulate GPS coordinates (just incrementing)
            lat = 40.7128 + (i * 0.0001)
            lon = -74.0060 + (i * 0.0001)
            
            # Simulate accelerometer (mostly gravity + small variations)
            accel_x = random.uniform(-0.5, 0.5)
            accel_y = random.uniform(-0.5, 0.5)
            accel_z = -9.8 + random.uniform(-0.2, 0.2)
            
            # Add harsh events for aggressive scenario
            if scenario == 'aggressive' and random.random() < 0.02:  # 2% chance
                if random.random() < 0.5:
                    # Harsh braking
                    speed *= 0.7
                    accel_x = -4.0
                else:
                    # Harsh acceleration
                    speed *= 1.3
                    accel_x = 3.0
            
            data.append(SensorData(
                timestamp=timestamp,
                latitude=lat,
                longitude=lon,
                speed=speed,
                bearing=90.0,
                accel_x=accel_x,
                accel_y=accel_y,
                accel_z=accel_z,
                gyro_x=random.uniform(-0.1, 0.1),
                gyro_y=random.uniform(-0.1, 0.1),
                gyro_z=random.uniform(-0.1, 0.1)
            ))
        
        logger.info(f"✅ Generated {len(data)} synthetic data points for {scenario} scenario")
        
        return data
    
    def start(self):
        """Start the simulation"""
        if not self.sensor_data:
            logger.error("No sensor data loaded!")
            return
        
        self.start_time = time.time()
        self.current_index = 0
        self.paused = False
        
        logger.info("▶️  Simulation started")
    
    def pause(self):
        """Pause the simulation"""
        self.paused = True
        logger.info("⏸️  Simulation paused")
    
    def resume(self):
        """Resume the simulation"""
        self.paused = False
        logger.info("▶️  Simulation resumed")
    
    def stop(self):
        """Stop the simulation"""
        self.current_index = 0
        self.start_time = None
        logger.info("⏹️  Simulation stopped")
    
    def get_current_state(self) -> Optional[SimulationState]:
        """
        Get current simulation state
        
        Returns:
            Current SimulationState or None if simulation not running
        """
        if self.paused or not self.sensor_data or self.start_time is None:
            return None
        
        # Calculate elapsed time
        elapsed = (time.time() - self.start_time) * self.replay_speed
        
        # Find corresponding sensor data point
        while self.current_index < len(self.sensor_data):
            sensor_point = self.sensor_data[self.current_index]
            data_elapsed = sensor_point.timestamp - self.sensor_data[0].timestamp
            
            if data_elapsed <= elapsed:
                # Determine road type and weather (simplified)
                road_type = self._determine_road_type(sensor_point.speed)
                weather = WeatherCondition.CLEAR  # Default
                speed_limit = road_type.get_speed_limit()
                
                state = SimulationState(
                    timestamp=time.time(),
                    sensor_data=sensor_point,
                    road_type=road_type,
                    weather=weather,
                    speed_limit=speed_limit
                )
                
                self.current_index += 1
                return state
            else:
                break
        
        # Check if we should loop
        if self.current_index >= len(self.sensor_data):
            if self.loop:
                logger.info("🔄 Looping simulation")
                self.current_index = 0
                self.start_time = time.time()
            else:
                logger.info("✅ Simulation complete")
                self.stop()
        
        return None
    
    def _determine_road_type(self, speed: Optional[float]) -> RoadType:
        """
        Determine road type from speed
        
        Args:
            speed: Current speed (km/h)
        
        Returns:
            Estimated road type
        """
        if speed is None:
            return RoadType.CITY
        
        if speed > 80:
            return RoadType.HIGHWAY
        elif speed > 50:
            return RoadType.CITY
        elif speed > 30:
            return RoadType.RESIDENTIAL
        else:
            return RoadType.SCHOOL_ZONE
    
    def stream(self) -> Generator[SimulationState, None, None]:
        """
        Stream simulation states
        
        Yields:
            SimulationState objects in real-time
        """
        self.start()
        
        while True:
            if not self.paused:
                state = self.get_current_state()
                
                if state is None:
                    if not self.loop:
                        break
                else:
                    yield state
            
            # Small sleep to prevent CPU spinning
            time.sleep(0.01)
    
    def get_progress(self) -> float:
        """
        Get simulation progress
        
        Returns:
            Progress percentage (0-100)
        """
        if not self.sensor_data:
            return 0.0
        
        return (self.current_index / len(self.sensor_data)) * 100.0


# Convenience function
def create_simulation(scenario: str = 'highway') -> SimulationEngine:
    """
    Create a simulation engine with a default scenario
    
    Args:
        scenario: Scenario name
    
    Returns:
        Configured SimulationEngine
    """
    engine = SimulationEngine()
    engine.load_default_scenario(scenario)
    return engine
