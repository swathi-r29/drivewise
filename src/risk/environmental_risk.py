"""
Environmental Risk Calculator

Calculates risk from environmental factors:
- Time of day (night driving)
- Weather conditions
- Road type
- Traffic density
"""

from dataclasses import dataclass

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import TimeOfDay, WeatherCondition, RoadType, RiskLevel
from core.utils import default_logger as logger


@dataclass
class EnvironmentalRiskResult:
    """Result from environmental risk calculation"""
    risk_score: float  # 0-100
    risk_level: RiskLevel
    time_multiplier: float
    weather_multiplier: float
    road_multiplier: float
    overall_multiplier: float


class EnvironmentalRiskCalculator:
    """
    Calculate risk from environmental context
    
    Applies multipliers based on:
    - Time of day (night = 1.5x)
    - Weather (rain/fog/snow = 1.3-2.0x)
    - Road type (highway vs residential)
    - Traffic density
    """
    
    def __init__(self):
        """Initialize environmental risk calculator"""
        logger.info("✅ Environmental risk calculator initialized")
    
    def get_time_multiplier(self, time_of_day: TimeOfDay) -> float:
        """
        Get risk multiplier for time of day
        
        Args:
            time_of_day: Current time of day
        
        Returns:
            Risk multiplier (1.0-1.5)
        """
        return time_of_day.get_risk_multiplier()
    
    def get_weather_multiplier(self, weather: WeatherCondition) -> float:
        """
        Get risk multiplier for weather
        
        Args:
            weather: Current weather condition
        
        Returns:
            Risk multiplier (1.0-2.0)
        """
        return weather.get_risk_multiplier()
    
    def get_road_multiplier(self, road_type: RoadType) -> float:
        """
        Get risk multiplier for road type
        
        Args:
            road_type: Current road type
        
        Returns:
            Risk multiplier (0.8-1.2)
        """
        # Highway driving is slightly riskier due to higher speeds
        if road_type == RoadType.HIGHWAY:
            return 1.2
        elif road_type == RoadType.CITY:
            return 1.0
        elif road_type == RoadType.RESIDENTIAL:
            return 0.9
        else:  # School zone
            return 0.8  # Lower speeds, but higher consequence
    
    def calculate_risk(
        self,
        time_of_day: TimeOfDay,
        weather: WeatherCondition,
        road_type: RoadType,
        base_risk: float = 50.0
    ) -> EnvironmentalRiskResult:
        """
        Calculate environmental risk
        
        Args:
            time_of_day: Current time of day
            weather: Current weather
            road_type: Current road type
            base_risk: Base risk score to apply multipliers to
        
        Returns:
            EnvironmentalRiskResult with multipliers
        """
        # Get individual multipliers
        time_mult = self.get_time_multiplier(time_of_day)
        weather_mult = self.get_weather_multiplier(weather)
        road_mult = self.get_road_multiplier(road_type)
        
        # Calculate overall multiplier
        overall_mult = time_mult * weather_mult * road_mult
        
        # Apply to base risk
        risk_score = min(100, base_risk * overall_mult)
        
        # Determine risk level
        risk_level = RiskLevel.from_score(risk_score)
        
        return EnvironmentalRiskResult(
            risk_score=risk_score,
            risk_level=risk_level,
            time_multiplier=time_mult,
            weather_multiplier=weather_mult,
            road_multiplier=road_mult,
            overall_multiplier=overall_mult
        )
    
    def get_combined_multiplier(
        self,
        time_of_day: TimeOfDay,
        weather: WeatherCondition,
        road_type: RoadType
    ) -> float:
        """
        Get combined environmental risk multiplier
        
        Args:
            time_of_day: Current time of day
            weather: Current weather
            road_type: Current road type
        
        Returns:
            Combined multiplier
        """
        result = self.calculate_risk(time_of_day, weather, road_type)
        return result.overall_multiplier


# Convenience function
def calculate_environmental_risk(
    time_of_day: TimeOfDay,
    weather: WeatherCondition,
    road_type: RoadType,
    base_risk: float = 50.0
) -> EnvironmentalRiskResult:
    """
    Calculate environmental risk
    
    Args:
        time_of_day: Time of day
        weather: Weather condition
        road_type: Road type
        base_risk: Base risk score
    
    Returns:
        EnvironmentalRiskResult
    """
    calculator = EnvironmentalRiskCalculator()
    return calculator.calculate_risk(time_of_day, weather, road_type, base_risk)
