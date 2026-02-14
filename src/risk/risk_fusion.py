"""
Risk Fusion Module

Combines multiple risk signals into unified risk assessment:
- Behavior risk (50% weight)
- Vehicle dynamics risk (30% weight)
- Environmental risk (20% weight)
"""

from dataclasses import dataclass
from typing import Optional

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import RiskLevel
from core.utils import default_logger as logger

from .behavior_risk import BehaviorRiskResult
from .vehicle_risk import VehicleRiskResult
from .environmental_risk import EnvironmentalRiskResult


@dataclass
class FusedRiskResult:
    """Result from multi-modal risk fusion"""
    overall_risk_score: float  # 0-100
    overall_risk_level: RiskLevel
    behavior_risk: float
    vehicle_risk: float
    environmental_risk: float
    risk_breakdown: dict
    alert_required: bool


class RiskFusion:
    """
    Multi-modal risk fusion engine
    
    Combines behavior, vehicle, and environmental risks using weighted fusion:
    - Behavior: 50% (most important - driver actions)
    - Vehicle: 30% (vehicle dynamics violations)
    - Environmental: 20% (context multipliers)
    """
    
    def __init__(
        self,
        behavior_weight: float = Config.BEHAVIOR_WEIGHT,
        vehicle_weight: float = Config.VEHICLE_WEIGHT,
        environmental_weight: float = Config.ENVIRONMENTAL_WEIGHT
    ):
        """
        Initialize risk fusion
        
        Args:
            behavior_weight: Weight for behavior risk (default: 0.5)
            vehicle_weight: Weight for vehicle risk (default: 0.3)
            environmental_weight: Weight for environmental risk (default: 0.2)
        """
        # Normalize weights
        total = behavior_weight + vehicle_weight + environmental_weight
        self.behavior_weight = behavior_weight / total
        self.vehicle_weight = vehicle_weight / total
        self.environmental_weight = environmental_weight / total
        
        logger.info(
            f"✅ Risk fusion initialized "
            f"(B:{self.behavior_weight:.1%}, "
            f"V:{self.vehicle_weight:.1%}, "
            f"E:{self.environmental_weight:.1%})"
        )
    
    def fuse_risks(
        self,
        behavior_result: Optional[BehaviorRiskResult] = None,
        vehicle_result: Optional[VehicleRiskResult] = None,
        environmental_result: Optional[EnvironmentalRiskResult] = None,
        drowsiness_score: float = 0.0
    ) -> FusedRiskResult:
        """
        Fuse multiple risk signals
        
        Args:
            behavior_result: Behavior risk result
            vehicle_result: Vehicle risk result
            environmental_result: Environmental risk result
            drowsiness_score: Drowsiness score (0-100)
        
        Returns:
            FusedRiskResult with overall risk
        """
        # Extract risk scores (default to 0 if not provided)
        behavior_risk = behavior_result.risk_score if behavior_result else 0.0
        vehicle_risk = vehicle_result.risk_score if vehicle_result else 0.0
        environmental_risk = environmental_result.risk_score if environmental_result else 0.0
        
        # Weighted fusion
        overall_risk = (
            behavior_risk * self.behavior_weight +
            vehicle_risk * self.vehicle_weight +
            environmental_risk * self.environmental_weight
        )
        
        # Add drowsiness bonus (drowsiness is critical)
        if drowsiness_score > 60:  # Drowsy
            overall_risk = min(100, overall_risk * 1.5)
        elif drowsiness_score > 30:  # Slightly drowsy
            overall_risk = min(100, overall_risk * 1.2)
        
        # Determine overall risk level
        overall_level = RiskLevel.from_score(overall_risk)
        
        # Create risk breakdown
        breakdown = {
            'behavior': behavior_risk,
            'vehicle': vehicle_risk,
            'environmental': environmental_risk,
            'drowsiness': drowsiness_score,
            'weights': {
                'behavior': self.behavior_weight,
                'vehicle': self.vehicle_weight,
                'environmental': self.environmental_weight
            }
        }
        
        # Determine if alert required
        alert_required = (
            overall_level in [RiskLevel.HIGH, RiskLevel.CRITICAL] or
            drowsiness_score > 60 or
            (behavior_result and behavior_result.is_distraction and behavior_result.confidence > 0.7)
        )
        
        return FusedRiskResult(
            overall_risk_score=overall_risk,
            overall_risk_level=overall_level,
            behavior_risk=behavior_risk,
            vehicle_risk=vehicle_risk,
            environmental_risk=environmental_risk,
            risk_breakdown=breakdown,
            alert_required=alert_required
        )
    
    def calculate_trend(
        self,
        risk_history: list,
        window_size: int = 30
    ) -> str:
        """
        Calculate risk trend
        
        Args:
            risk_history: List of recent risk scores
            window_size: Window size for trend calculation
        
        Returns:
            Trend description ('increasing', 'decreasing', 'stable')
        """
        if len(risk_history) < 10:
            return 'stable'
        
        # Compare recent vs older
        recent = risk_history[-window_size//2:]
        older = risk_history[-window_size:-window_size//2]
        
        recent_avg = sum(recent) / len(recent)
        older_avg = sum(older) / len(older)
        
        diff = recent_avg - older_avg
        
        if diff > 10:
            return 'increasing'
        elif diff < -10:
            return 'decreasing'
        else:
            return 'stable'


# Convenience function
def fuse_all_risks(
    behavior_risk: float,
    vehicle_risk: float,
    environmental_risk: float,
    drowsiness_score: float = 0.0
) -> float:
    """
    Fuse all risk scores
    
    Args:
        behavior_risk: Behavior risk score
        vehicle_risk: Vehicle risk score
        environmental_risk: Environmental risk score
        drowsiness_score: Drowsiness score
    
    Returns:
        Overall risk score
    """
    fusion = RiskFusion()
    
    # Create mock results
    from .behavior_risk import BehaviorRiskResult
    from .vehicle_risk import VehicleRiskResult
    from .environmental_risk import EnvironmentalRiskResult
    from core.constants import RiskLevel
    
    behavior_result = BehaviorRiskResult(
        risk_score=behavior_risk,
        risk_level=RiskLevel.from_score(behavior_risk),
        behavior_class=0,
        behavior_name="",
        is_distraction=False,
        confidence=1.0
    )
    
    vehicle_result = VehicleRiskResult(
        risk_score=vehicle_risk,
        risk_level=RiskLevel.from_score(vehicle_risk),
        speed_risk=vehicle_risk,
        acceleration_risk=0.0,
        violations=[]
    )
    
    environmental_result = EnvironmentalRiskResult(
        risk_score=environmental_risk,
        risk_level=RiskLevel.from_score(environmental_risk),
        time_multiplier=1.0,
        weather_multiplier=1.0,
        road_multiplier=1.0,
        overall_multiplier=1.0
    )
    
    result = fusion.fuse_risks(
        behavior_result,
        vehicle_result,
        environmental_result,
        drowsiness_score
    )
    
    return result.overall_risk_score
