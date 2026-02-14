"""
DriveWise Alert Module

This module contains alert system components:
- Alert manager (coordinates all alerts)
- Audio alerts (pygame sounds)
- Visual alerts (OpenCV overlays)
- Escalation controller
"""

__version__ = "1.0.0"

from .alert_manager import AlertManager, Alert, AlertType

__all__ = [
    'AlertManager',
    'Alert',
    'AlertType'
]
