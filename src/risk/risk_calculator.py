"""
Main Risk Calculator

Orchestrates all risk assessment modules and provides unified risk calculation.
This is the main entry point for risk assessment in the DriveWise system.
"""

from typing import Optional
from dataclasses import dataclass
from collections import deque

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import RiskLevel, TimeOfDay, WeatherCondition, RoadType
from core.utils import default_logger as logger

from .behavior_risk import BehaviorRiskCalculator, BehaviorRiskResult
from .vehicle_risk import VehicleRiskCalculator, VehicleRiskResult
from .environmental_risk import EnvironmentalRiskCalculator, EnvironmentalRiskResult
from .risk_fusion import RiskFusion, FusedRiskResult


@dataclass
class ComprehensiveRiskAssessment:
    """Complete risk assessment result"""
    # Overall risk
    overall_risk_score: float
    overall_risk_level: RiskLevel
    alert_required: bool
    
    # Component risks
    behavior_result: Optional[BehaviorRiskResult]
    vehicle_result: Optional[VehicleRiskResult]
    environmental_result: Optional[EnvironmentalRiskResult]
    fused_result: FusedRiskResult
    
    # Additional info
    drowsiness_score: float
    risk_trend: str
    violations: list


class RiskCalculator:
    """
    Main risk calculator orchestrating all risk assessment modules
    
    This is the central component that:
    1. Receives inputs from all sensors and vision system
    2. Calculates individual risk components
    3. Fuses risks into overall assessment
    4. Tracks risk history and trends
    5. Determines alert requirements
    """
    
    def __init__(self):
        """Initialize risk calculator"""
        # Initialize sub-calculators
        self.behavior_calc = BehaviorRiskCalculator()
        self.vehicle_calc = VehicleRiskCalculator()
        self.environmental_calc = EnvironmentalRiskCalculator()
        self.fusion = RiskFusion()
        
        # Risk history for trend analysis
        self.risk_history = deque(maxlen=100)
        
        logger.info("✅ Main risk calculator initialized")
    
    def calculate_comprehensive_risk(
        self,
        # Behavior inputs
        behavior_class: Optional[int] = None,
        behavior_confidence: Optional[float] = None,
        
        # Vehicle inputs
        current_speed: Optional[float] = None,
        speed_limit: float = 50.0,
        acceleration: Optional[float] = None,
        
        # Environmental inputs
        time_of_day: TimeOfDay = TimeOfDay.DAY,
        weather: WeatherCondition = WeatherCondition.CLEAR,
        road_type: RoadType = RoadType.CITY,
        
        # Drowsiness input
        drowsiness_score: float = 0.0
    ) -> ComprehensiveRiskAssessment:
        """
        Calculate comprehensive risk assessment
        
        Args:
            behavior_class: Detected behavior class (0-9)
            behavior_confidence: Behavior prediction confidence
            current_speed: Current vehicle speed (km/h)
            speed_limit: Speed limit (km/h)
            acceleration: Current acceleration (m/s²)
            time_of_day: Current time of day
            weather: Current weather condition
            road_type: Current road type
            drowsiness_score: Drowsiness score (0-100)
        
        Returns:
            ComprehensiveRiskAssessment with all risk components
        """
        violations = []
        
        # 1. Calculate behavior risk
        behavior_result = None
        if behavior_class is not None and behavior_confidence is not None:
            behavior_result = self.behavior_calc.calculate_risk(
                behavior_class,
                behavior_confidence
            )
        
        # 2. Calculate vehicle risk
        vehicle_result = None
        if current_speed is not None:
            vehicle_result = self.vehicle_calc.calculate_risk(
                current_speed,
                speed_limit,
                acceleration
            )
            violations.extend(vehicle_result.violations)
        
        # 3. Calculate environmental risk
        # Environmental risk is a multiplier, so we need a base risk
        base_risk = 50.0  # Neutral base
        if behavior_result:
            base_risk = behavior_result.risk_score
        elif vehicle_result:
            base_risk = vehicle_result.risk_score
        
        environmental_result = self.environmental_calc.calculate_risk(
            time_of_day,
            weather,
            road_type,
            base_risk
        )
        
        # 4. Fuse all risks
        fused_result = self.fusion.fuse_risks(
            behavior_result,
            vehicle_result,
            environmental_result,
            drowsiness_score
        )
        
        # 5. Track risk history
        self.risk_history.append(fused_result.overall_risk_score)
        
        # 6. Calculate risk trend
        risk_trend = self.fusion.calculate_trend(list(self.risk_history))
        
        # 7. Determine overall alert requirement
        alert_required = fused_result.alert_required
        
        # Add drowsiness to violations if high
        if drowsiness_score > 60:
            violations.append(f"Drowsiness detected: {drowsiness_score:.1f}/100")
        
        return ComprehensiveRiskAssessment(
            overall_risk_score=fused_result.overall_risk_score,
            overall_risk_level=fused_result.overall_risk_level,
            alert_required=alert_required,
            behavior_result=behavior_result,
            vehicle_result=vehicle_result,
            environmental_result=environmental_result,
            fused_result=fused_result,
            drowsiness_score=drowsiness_score,
            risk_trend=risk_trend,
            violations=violations
        )
    
    def get_risk_summary(self, assessment: ComprehensiveRiskAssessment) -> dict:
        """
        Get human-readable risk summary
        
        Args:
            assessment: ComprehensiveRiskAssessment
        
        Returns:
            Dictionary with risk summary
        """
        summary = {
            'overall_risk': f"{assessment.overall_risk_score:.1f}/100",
            'risk_level': assessment.overall_risk_level.name,
            'alert_required': assessment.alert_required,
            'risk_trend': assessment.risk_trend,
            'components': {
                'behavior': f"{assessment.fused_result.behavior_risk:.1f}/100" if assessment.behavior_result else "N/A",
                'vehicle': f"{assessment.fused_result.vehicle_risk:.1f}/100" if assessment.vehicle_result else "N/A",
                'environmental': f"{assessment.fused_result.environmental_risk:.1f}/100" if assessment.environmental_result else "N/A",
                'drowsiness': f"{assessment.drowsiness_score:.1f}/100"
            },
            'violations': assessment.violations
        }
        
        return summary
    
    def reset(self):
        """Reset all calculators and history"""
        self.vehicle_calc.reset()
        self.risk_history.clear()
        logger.info("Risk calculator reset")


# Convenience function
def calculate_risk(
    behavior_class: int = 0,
    behavior_confidence: float = 1.0,
    speed: float = 50.0,
    speed_limit: float = 50.0,
    drowsiness_score: float = 0.0
) -> float:
    """
    Quick risk calculation
    
    Args:
        behavior_class: Behavior class
        behavior_confidence: Confidence
        speed: Current speed
        speed_limit: Speed limit
        drowsiness_score: Drowsiness score
    
    Returns:
        Overall risk score
    """
    calculator = RiskCalculator()
    assessment = calculator.calculate_comprehensive_risk(
        behavior_class=behavior_class,
        behavior_confidence=behavior_confidence,
        current_speed=speed,
        speed_limit=speed_limit,
        drowsiness_score=drowsiness_score
    )
    return assessment.overall_risk_score
