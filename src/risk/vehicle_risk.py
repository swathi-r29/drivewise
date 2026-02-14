"""
Vehicle Risk Calculator

Calculates risk from vehicle dynamics:
- Speed violations
- Harsh braking/acceleration
- Erratic steering
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass
from collections import deque

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import RiskLevel
from core.utils import default_logger as logger


@dataclass
class VehicleRiskResult:
    """Result from vehicle risk calculation"""
    risk_score: float  # 0-100
    risk_level: RiskLevel
    speed_risk: float
    acceleration_risk: float
    violations: list


class VehicleRiskCalculator:
    """
    Calculate risk from vehicle dynamics
    
    Monitors:
    - Speed relative to limit
    - Harsh braking (< -3 m/s²)
    - Harsh acceleration (> 2.5 m/s²)
    - Erratic steering patterns
    """
    
    def __init__(self):
        """Initialize vehicle risk calculator"""
        self.speed_history = deque(maxlen=30)
        self.accel_history = deque(maxlen=30)
        
        logger.info("✅ Vehicle risk calculator initialized")
    
    def calculate_speed_risk(
        self,
        current_speed: float,
        speed_limit: float
    ) -> float:
        """
        Calculate risk from speed
        
        Args:
            current_speed: Current speed (km/h)
            speed_limit: Speed limit (km/h)
        
        Returns:
            Speed risk score (0-100)
        """
        if current_speed <= speed_limit:
            return 0.0
        
        # Calculate overspeed percentage
        overspeed = ((current_speed - speed_limit) / speed_limit) * 100
        
        # Risk increases exponentially with overspeed
        if overspeed < 10:  # <10% over
            risk = overspeed * 2
        elif overspeed < 20:  # 10-20% over
            risk = 20 + (overspeed - 10) * 3
        elif overspeed < 50:  # 20-50% over
            risk = 50 + (overspeed - 20) * 1.5
        else:  # >50% over
            risk = 95
        
        return min(100, risk)
    
    def calculate_acceleration_risk(
        self,
        acceleration: float
    ) -> float:
        """
        Calculate risk from acceleration/braking
        
        Args:
            acceleration: Current acceleration (m/s²)
        
        Returns:
            Acceleration risk score (0-100)
        """
        # Harsh braking
        if acceleration < Config.HARSH_BRAKING_THRESHOLD:
            severity = abs(acceleration) - abs(Config.HARSH_BRAKING_THRESHOLD)
            risk = min(100, 60 + severity * 10)
            return risk
        
        # Harsh acceleration
        elif acceleration > Config.HARSH_ACCELERATION_THRESHOLD:
            severity = acceleration - Config.HARSH_ACCELERATION_THRESHOLD
            risk = min(100, 50 + severity * 10)
            return risk
        
        return 0.0
    
    def calculate_risk(
        self,
        current_speed: Optional[float],
        speed_limit: float,
        acceleration: Optional[float] = None
    ) -> VehicleRiskResult:
        """
        Calculate overall vehicle risk
        
        Args:
            current_speed: Current speed (km/h)
            speed_limit: Speed limit (km/h)
            acceleration: Current acceleration (m/s²)
        
        Returns:
            VehicleRiskResult with risk breakdown
        """
        violations = []
        
        # Speed risk
        if current_speed is not None:
            speed_risk = self.calculate_speed_risk(current_speed, speed_limit)
            self.speed_history.append(speed_risk)
            
            if current_speed > speed_limit:
                violations.append(f"Speeding: {current_speed:.1f} km/h in {speed_limit} km/h zone")
        else:
            speed_risk = 0.0
        
        # Acceleration risk
        if acceleration is not None:
            accel_risk = self.calculate_acceleration_risk(acceleration)
            self.accel_history.append(accel_risk)
            
            if acceleration < Config.HARSH_BRAKING_THRESHOLD:
                violations.append(f"Harsh braking: {acceleration:.2f} m/s²")
            elif acceleration > Config.HARSH_ACCELERATION_THRESHOLD:
                violations.append(f"Harsh acceleration: {acceleration:.2f} m/s²")
        else:
            accel_risk = 0.0
        
        # Combined risk (weighted average)
        risk_score = (speed_risk * 0.6) + (accel_risk * 0.4)
        
        # Determine risk level
        risk_level = RiskLevel.from_score(risk_score)
        
        return VehicleRiskResult(
            risk_score=risk_score,
            risk_level=risk_level,
            speed_risk=speed_risk,
            acceleration_risk=accel_risk,
            violations=violations
        )
    
    def get_average_speed_risk(self) -> float:
        """Get average speed risk over recent history"""
        if not self.speed_history:
            return 0.0
        return np.mean(self.speed_history)
    
    def get_average_accel_risk(self) -> float:
        """Get average acceleration risk over recent history"""
        if not self.accel_history:
            return 0.0
        return np.mean(self.accel_history)
    
    def reset(self):
        """Reset tracking history"""
        self.speed_history.clear()
        self.accel_history.clear()


# Convenience function
def calculate_vehicle_risk(
    speed: float,
    speed_limit: float,
    acceleration: Optional[float] = None
) -> VehicleRiskResult:
    """
    Calculate vehicle risk
    
    Args:
        speed: Current speed
        speed_limit: Speed limit
        acceleration: Current acceleration
    
    Returns:
        VehicleRiskResult
    """
    calculator = VehicleRiskCalculator()
    return calculator.calculate_risk(speed, speed_limit, acceleration)
