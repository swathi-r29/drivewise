"""
Behavior Risk Calculator

Calculates risk scores based on driver behavior classification.
Different behaviors have different risk levels.
"""

import numpy as np
from typing import Dict
from dataclasses import dataclass

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import BehaviorClass, RiskLevel
from core.utils import default_logger as logger


@dataclass
class BehaviorRiskResult:
    """Result from behavior risk calculation"""
    risk_score: float  # 0-100
    risk_level: RiskLevel
    behavior_class: int
    behavior_name: str
    is_distraction: bool
    confidence: float


class BehaviorRiskCalculator:
    """
    Calculate risk scores from driver behavior
    
    Risk scoring:
    - Safe driving (c0): 0-10
    - Minor distractions (c5, c9): 20-40
    - Moderate distractions (c6, c7, c8): 40-60
    - Severe distractions (c1, c2, c3, c4): 70-90
    """
    
    # Risk scores for each behavior class
    BEHAVIOR_RISK_SCORES = {
        0: 5,    # c0: Safe driving
        1: 85,   # c1: Texting - right
        2: 80,   # c2: Phone call - right
        3: 85,   # c3: Texting - left
        4: 80,   # c4: Phone call - left
        5: 35,   # c5: Operating radio
        6: 50,   # c6: Drinking
        7: 55,   # c7: Reaching behind
        8: 45,   # c8: Grooming
        9: 30    # c9: Talking to passenger
    }
    
    def __init__(self):
        """Initialize behavior risk calculator"""
        logger.info("✅ Behavior risk calculator initialized")
    
    def calculate_risk(
        self,
        behavior_class: int,
        confidence: float
    ) -> BehaviorRiskResult:
        """
        Calculate risk from behavior classification
        
        Args:
            behavior_class: Predicted behavior class (0-9)
            confidence: Prediction confidence (0-1)
        
        Returns:
            BehaviorRiskResult with risk score and level
        """
        # Get base risk score
        base_risk = self.BEHAVIOR_RISK_SCORES.get(behavior_class, 50)
        
        # Adjust by confidence
        # Low confidence reduces risk score (might be false positive)
        risk_score = base_risk * confidence
        
        # Determine risk level
        risk_level = RiskLevel.from_score(risk_score)
        
        # Get behavior name
        behavior_name = BehaviorClass.get_label(behavior_class)
        
        # Check if distraction
        is_distraction = BehaviorClass.is_distraction(behavior_class)
        
        return BehaviorRiskResult(
            risk_score=risk_score,
            risk_level=risk_level,
            behavior_class=behavior_class,
            behavior_name=behavior_name,
            is_distraction=is_distraction,
            confidence=confidence
        )
    
    def calculate_temporal_risk(
        self,
        behavior_history: list,
        window_size: int = 30
    ) -> float:
        """
        Calculate risk considering temporal patterns
        
        Args:
            behavior_history: List of recent behavior classes
            window_size: Number of recent frames to consider
        
        Returns:
            Temporal risk score (0-100)
        """
        if not behavior_history:
            return 0.0
        
        # Consider only recent history
        recent = behavior_history[-window_size:]
        
        # Calculate average risk
        risks = [self.BEHAVIOR_RISK_SCORES.get(b, 50) for b in recent]
        avg_risk = np.mean(risks)
        
        # Bonus risk for sustained distractions
        distraction_count = sum(1 for b in recent if BehaviorClass.is_distraction(b))
        distraction_ratio = distraction_count / len(recent)
        
        # Add penalty for sustained distraction
        if distraction_ratio > 0.7:  # >70% distracted
            avg_risk *= 1.3
        elif distraction_ratio > 0.5:  # >50% distracted
            avg_risk *= 1.15
        
        return min(100, avg_risk)
    
    def get_risk_multiplier(self, behavior_class: int) -> float:
        """
        Get risk multiplier for a behavior
        
        Args:
            behavior_class: Behavior class
        
        Returns:
            Risk multiplier (1.0-3.0)
        """
        risk_score = self.BEHAVIOR_RISK_SCORES.get(behavior_class, 50)
        
        # Convert to multiplier (1.0 = safe, 3.0 = very risky)
        return 1.0 + (risk_score / 50.0)


# Convenience function
def calculate_behavior_risk(behavior_class: int, confidence: float) -> BehaviorRiskResult:
    """
    Calculate behavior risk
    
    Args:
        behavior_class: Behavior class
        confidence: Prediction confidence
    
    Returns:
        BehaviorRiskResult
    """
    calculator = BehaviorRiskCalculator()
    return calculator.calculate_risk(behavior_class, confidence)
