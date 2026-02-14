"""
Alert Manager Module

Manages all alerts in the DriveWise system:
- Coordinates audio and visual alerts
- Implements cooldown logic
- Tracks alert history
- Progressive escalation
"""

import time
from enum import Enum
from dataclasses import dataclass
from typing import Optional, List
from collections import deque

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import RiskLevel
from core.utils import default_logger as logger


class AlertType(Enum):
    """Types of alerts"""
    DROWSINESS = "drowsiness"
    DISTRACTION = "distraction"
    SPEEDING = "speeding"
    HARSH_BRAKING = "harsh_braking"
    HARSH_ACCELERATION = "harsh_acceleration"
    HIGH_RISK = "high_risk"
    CRITICAL_RISK = "critical_risk"


@dataclass
class Alert:
    """Alert data structure"""
    alert_type: AlertType
    severity: RiskLevel
    message: str
    timestamp: float
    requires_audio: bool = True
    requires_visual: bool = True


class AlertManager:
    """
    Central alert management system
    
    Features:
    - Cooldown periods to prevent alert spam
    - Alert history tracking
    - Progressive escalation
    - Audio/visual coordination
    """
    
    def __init__(
        self,
        cooldown_seconds: float = Config.ALERT_COOLDOWN
    ):
        """
        Initialize alert manager
        
        Args:
            cooldown_seconds: Minimum time between similar alerts
        """
        self.cooldown_seconds = cooldown_seconds
        
        # Track last alert time for each type
        self.last_alert_time = {}
        
        # Alert history
        self.alert_history = deque(maxlen=100)
        
        # Current active alerts
        self.active_alerts: List[Alert] = []
        
        logger.info(f"✅ Alert manager initialized (cooldown: {cooldown_seconds}s)")
    
    def should_trigger_alert(
        self,
        alert_type: AlertType,
        current_time: Optional[float] = None
    ) -> bool:
        """
        Check if alert should be triggered based on cooldown
        
        Args:
            alert_type: Type of alert
            current_time: Current timestamp (None = use time.time())
        
        Returns:
            True if alert should be triggered, False if in cooldown
        """
        if current_time is None:
            current_time = time.time()
        
        last_time = self.last_alert_time.get(alert_type, 0)
        
        if current_time - last_time >= self.cooldown_seconds:
            return True
        
        return False
    
    def trigger_alert(
        self,
        alert_type: AlertType,
        severity: RiskLevel,
        message: str,
        requires_audio: bool = True,
        requires_visual: bool = True
    ) -> Optional[Alert]:
        """
        Trigger an alert
        
        Args:
            alert_type: Type of alert
            severity: Alert severity
            message: Alert message
            requires_audio: Whether to play audio
            requires_visual: Whether to show visual
        
        Returns:
            Alert object if triggered, None if in cooldown
        """
        current_time = time.time()
        
        # Check cooldown
        if not self.should_trigger_alert(alert_type, current_time):
            return None
        
        # Create alert
        alert = Alert(
            alert_type=alert_type,
            severity=severity,
            message=message,
            timestamp=current_time,
            requires_audio=requires_audio,
            requires_visual=requires_visual
        )
        
        # Update last alert time
        self.last_alert_time[alert_type] = current_time
        
        # Add to history
        self.alert_history.append(alert)
        
        # Add to active alerts
        self.active_alerts.append(alert)
        
        logger.warning(f"🚨 ALERT: {alert_type.value} - {message}")
        
        return alert
    
    def check_and_trigger_alerts(
        self,
        risk_score: float,
        risk_level: RiskLevel,
        drowsiness_score: float,
        behavior_is_distraction: bool,
        violations: List[str]
    ) -> List[Alert]:
        """
        Check conditions and trigger appropriate alerts
        
        Args:
            risk_score: Overall risk score
            risk_level: Overall risk level
            drowsiness_score: Drowsiness score
            behavior_is_distraction: Whether driver is distracted
            violations: List of violations
        
        Returns:
            List of triggered alerts
        """
        triggered_alerts = []
        
        # Critical risk alert
        if risk_level == RiskLevel.CRITICAL:
            alert = self.trigger_alert(
                AlertType.CRITICAL_RISK,
                RiskLevel.CRITICAL,
                f"CRITICAL RISK DETECTED! Risk score: {risk_score:.1f}/100"
            )
            if alert:
                triggered_alerts.append(alert)
        
        # High risk alert
        elif risk_level == RiskLevel.HIGH:
            alert = self.trigger_alert(
                AlertType.HIGH_RISK,
                RiskLevel.HIGH,
                f"High risk detected. Risk score: {risk_score:.1f}/100"
            )
            if alert:
                triggered_alerts.append(alert)
        
        # Drowsiness alert
        if drowsiness_score > 60:
            alert = self.trigger_alert(
                AlertType.DROWSINESS,
                RiskLevel.HIGH if drowsiness_score > 80 else RiskLevel.MEDIUM,
                f"DROWSINESS DETECTED! Score: {drowsiness_score:.1f}/100"
            )
            if alert:
                triggered_alerts.append(alert)
        
        # Distraction alert
        if behavior_is_distraction:
            alert = self.trigger_alert(
                AlertType.DISTRACTION,
                RiskLevel.MEDIUM,
                "Driver distraction detected! Keep eyes on road."
            )
            if alert:
                triggered_alerts.append(alert)
        
        # Violation-specific alerts
        for violation in violations:
            if "Speeding" in violation:
                alert = self.trigger_alert(
                    AlertType.SPEEDING,
                    RiskLevel.MEDIUM,
                    violation
                )
                if alert:
                    triggered_alerts.append(alert)
            
            elif "Harsh braking" in violation:
                alert = self.trigger_alert(
                    AlertType.HARSH_BRAKING,
                    RiskLevel.MEDIUM,
                    violation
                )
                if alert:
                    triggered_alerts.append(alert)
            
            elif "Harsh acceleration" in violation:
                alert = self.trigger_alert(
                    AlertType.HARSH_ACCELERATION,
                    RiskLevel.LOW,
                    violation
                )
                if alert:
                    triggered_alerts.append(alert)
        
        return triggered_alerts
    
    def clear_active_alerts(self):
        """Clear all active alerts"""
        self.active_alerts.clear()
    
    def get_alert_count(self, alert_type: Optional[AlertType] = None) -> int:
        """
        Get count of alerts
        
        Args:
            alert_type: Specific alert type (None = all alerts)
        
        Returns:
            Count of alerts
        """
        if alert_type is None:
            return len(self.alert_history)
        
        return sum(1 for alert in self.alert_history if alert.alert_type == alert_type)
    
    def get_alert_summary(self) -> dict:
        """
        Get summary of all alerts
        
        Returns:
            Dictionary with alert statistics
        """
        summary = {
            'total_alerts': len(self.alert_history),
            'by_type': {},
            'by_severity': {}
        }
        
        for alert in self.alert_history:
            # Count by type
            type_name = alert.alert_type.value
            summary['by_type'][type_name] = summary['by_type'].get(type_name, 0) + 1
            
            # Count by severity
            severity_name = alert.severity.name
            summary['by_severity'][severity_name] = summary['by_severity'].get(severity_name, 0) + 1
        
        return summary


# Convenience function
def create_alert_manager() -> AlertManager:
    """Create and return an AlertManager instance"""
    return AlertManager()
