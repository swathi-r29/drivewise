"""
DriveWise System Constants

This module contains all constant values, enumerations, and class definitions
used throughout the DriveWise system.
"""

from enum import Enum, auto
from typing import List, Tuple

# ==================== BEHAVIOR CLASSES ====================

class BehaviorClass(Enum):
    """Driver behavior classification classes (from State Farm dataset)"""
    SAFE_DRIVING = 0        # c0: Safe driving
    TEXTING_RIGHT = 1       # c1: Texting - right hand
    PHONE_RIGHT = 2         # c2: Talking on phone - right
    TEXTING_LEFT = 3        # c3: Texting - left hand
    PHONE_LEFT = 4          # c4: Talking on phone - left
    OPERATING_RADIO = 5     # c5: Operating radio
    DRINKING = 6            # c6: Drinking
    REACHING_BEHIND = 7     # c7: Reaching behind
    GROOMING = 8            # c8: Hair and makeup
    TALKING_PASSENGER = 9   # c9: Talking to passenger
    
    @classmethod
    def get_label(cls, class_id: int) -> str:
        """Get human-readable label for behavior class"""
        labels = {
            0: "Safe Driving",
            1: "Texting (Right Hand)",
            2: "Phone Call (Right Hand)",
            3: "Texting (Left Hand)",
            4: "Phone Call (Left Hand)",
            5: "Operating Radio",
            6: "Drinking",
            7: "Reaching Behind",
            8: "Grooming",
            9: "Talking to Passenger"
        }
        return labels.get(class_id, "Unknown")
    
    @classmethod
    def is_distraction(cls, class_id: int) -> bool:
        """Check if behavior is a distraction (not safe driving)"""
        return class_id != cls.SAFE_DRIVING.value


# ==================== RISK LEVELS ====================

class RiskLevel(Enum):
    """Risk level classification"""
    LOW = "LOW"              # 0-30: Safe, minimal risk
    MEDIUM = "MEDIUM"        # 31-60: Moderate risk, attention needed
    HIGH = "HIGH"            # 61-80: High risk, immediate action required
    CRITICAL = "CRITICAL"    # 81-100: Critical risk, emergency alert
    
    @classmethod
    def from_score(cls, score: float) -> 'RiskLevel':
        """Get risk level from numeric score (0-100)"""
        if score <= 30:
            return cls.LOW
        elif score <= 60:
            return cls.MEDIUM
        elif score <= 80:
            return cls.HIGH
        else:
            return cls.CRITICAL
    
    def get_color(self) -> Tuple[int, int, int]:
        """Get RGB color for risk level (BGR format for OpenCV)"""
        colors = {
            'LOW': (0, 255, 0),        # Green
            'MEDIUM': (0, 255, 255),   # Yellow
            'HIGH': (0, 165, 255),     # Orange
            'CRITICAL': (0, 0, 255)    # Red
        }
        return colors[self.value]


# ==================== ALERT TYPES ====================

class AlertType(Enum):
    """Types of alerts that can be triggered"""
    AUDIO = auto()           # Audio beep/alarm
    VISUAL = auto()          # On-screen visual warning
    COMBINED = auto()        # Both audio and visual
    HAPTIC = auto()          # Vibration (for future hardware)
    
    
class AlertSeverity(Enum):
    """Alert severity levels"""
    GENTLE = "gentle"        # Gentle reminder
    WARNING = "warning"      # Warning alert
    CRITICAL = "critical"    # Critical alarm


# ==================== DROWSINESS STATES ====================

class DrowsinessState(Enum):
    """Drowsiness detection states"""
    ALERT = 0               # Fully alert
    SLIGHTLY_DROWSY = 1     # Showing early signs
    DROWSY = 2              # Clearly drowsy
    MICROSLEEP = 3          # Microsleep detected


# ==================== ROAD TYPES ====================

class RoadType(Enum):
    """Types of roads with different speed limits and risk profiles"""
    HIGHWAY = "highway"
    CITY = "city"
    RESIDENTIAL = "residential"
    SCHOOL_ZONE = "school_zone"
    RURAL = "rural"
    
    def get_speed_limit(self) -> int:
        """Get default speed limit for road type (km/h)"""
        limits = {
            'highway': 100,
            'city': 50,
            'residential': 40,
            'school_zone': 30,
            'rural': 80
        }
        return limits[self.value]


# ==================== WEATHER CONDITIONS ====================

class WeatherCondition(Enum):
    """Weather conditions affecting driving risk"""
    CLEAR = "clear"
    RAIN = "rain"
    FOG = "fog"
    SNOW = "snow"
    HEAVY_RAIN = "heavy_rain"
    
    def get_risk_multiplier(self) -> float:
        """Get risk multiplier for weather condition"""
        multipliers = {
            'clear': 1.0,
            'rain': 1.3,
            'fog': 1.8,
            'snow': 2.0,
            'heavy_rain': 1.6
        }
        return multipliers[self.value]


# ==================== TIME OF DAY ====================

class TimeOfDay(Enum):
    """Time of day categories"""
    MORNING = "morning"      # 6:00 - 12:00
    AFTERNOON = "afternoon"  # 12:00 - 18:00
    EVENING = "evening"      # 18:00 - 22:00
    NIGHT = "night"          # 22:00 - 6:00
    
    def get_risk_multiplier(self) -> float:
        """Get risk multiplier for time of day"""
        multipliers = {
            'morning': 1.0,
            'afternoon': 1.0,
            'evening': 1.2,
            'night': 1.5
        }
        return multipliers[self.value]
    
    @classmethod
    def from_hour(cls, hour: int) -> 'TimeOfDay':
        """Get time of day from hour (0-23)"""
        if 6 <= hour < 12:
            return cls.MORNING
        elif 12 <= hour < 18:
            return cls.AFTERNOON
        elif 18 <= hour < 22:
            return cls.EVENING
        else:
            return cls.NIGHT


# ==================== TRAFFIC DENSITY ====================

class TrafficDensity(Enum):
    """Traffic density levels"""
    LIGHT = "light"
    MODERATE = "moderate"
    HEAVY = "heavy"
    
    def get_risk_multiplier(self) -> float:
        """Get risk multiplier for traffic density"""
        multipliers = {
            'light': 1.0,
            'moderate': 1.1,
            'heavy': 1.2
        }
        return multipliers[self.value]


# ==================== DRIVING STYLE ====================

class DrivingStyle(Enum):
    """Driving style classification from sensor data"""
    NORMAL = 0              # Normal, safe driving
    AGGRESSIVE = 1          # Aggressive driving (harsh braking, speeding)
    DROWSY = 2              # Drowsy driving pattern
    DISTRACTED = 3          # Distracted driving pattern
    
    @classmethod
    def get_label(cls, style_id: int) -> str:
        """Get human-readable label for driving style"""
        labels = {
            0: "Normal Driving",
            1: "Aggressive Driving",
            2: "Drowsy Driving",
            3: "Distracted Driving"
        }
        return labels.get(style_id, "Unknown")


# ==================== VEHICLE EVENTS ====================

class VehicleEvent(Enum):
    """Vehicle dynamics events detected from sensor data"""
    HARSH_BRAKING = "harsh_braking"
    HARSH_ACCELERATION = "harsh_acceleration"
    ERRATIC_STEERING = "erratic_steering"
    UNSAFE_LANE_CHANGE = "unsafe_lane_change"
    OVERSPEEDING = "overspeeding"
    TAILGATING = "tailgating"
    SUDDEN_STOP = "sudden_stop"


# ==================== FACIAL LANDMARKS ====================

# MediaPipe Face Mesh landmark indices for key features
class FaceLandmarks:
    """Indices for MediaPipe Face Mesh landmarks"""
    
    # Left eye landmarks (6 points for EAR calculation)
    LEFT_EYE = [362, 385, 387, 263, 373, 380]
    
    # Right eye landmarks (6 points for EAR calculation)
    RIGHT_EYE = [33, 160, 158, 133, 153, 144]
    
    # Mouth landmarks (for MAR calculation)
    MOUTH_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308]
    MOUTH_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415]
    
    # Nose tip (for head pose)
    NOSE_TIP = 1
    
    # Chin
    CHIN = 152
    
    # Left and right eye corners
    LEFT_EYE_CORNER = 263
    RIGHT_EYE_CORNER = 33


# ==================== COLOR CONSTANTS ====================

class Colors:
    """BGR color constants for OpenCV"""
    # Basic colors
    RED = (0, 0, 255)
    GREEN = (0, 255, 0)
    BLUE = (255, 0, 0)
    YELLOW = (0, 255, 255)
    ORANGE = (0, 165, 255)
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    
    # Risk level colors
    RISK_LOW = GREEN
    RISK_MEDIUM = YELLOW
    RISK_HIGH = ORANGE
    RISK_CRITICAL = RED
    
    # UI colors
    TEXT_COLOR = WHITE
    BACKGROUND_COLOR = (50, 50, 50)
    OVERLAY_COLOR = (0, 0, 0)


# ==================== DATASET CONSTANTS ====================

# State Farm dataset class names
STATE_FARM_CLASSES = [
    'c0', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8', 'c9'
]

# Number of classes
NUM_BEHAVIOR_CLASSES = 10
NUM_DRIVING_STYLE_CLASSES = 4
NUM_DROWSINESS_CLASSES = 2  # Alert / Drowsy

# Image dimensions
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
IMAGE_CHANNELS = 3

# Sequence lengths for temporal models
DROWSINESS_SEQUENCE_LENGTH = 30  # frames
DRIVING_STYLE_SEQUENCE_LENGTH = 600  # 60 seconds at 10 Hz


# ==================== SENSOR DATA CONSTANTS ====================

# UAH-DriveSet sensor data columns
GPS_COLUMNS = ['timestamp', 'latitude', 'longitude', 'speed', 'bearing']
ACCELEROMETER_COLUMNS = ['timestamp', 'accel_x', 'accel_y', 'accel_z']
GYROSCOPE_COLUMNS = ['timestamp', 'gyro_x', 'gyro_y', 'gyro_z']

# Sensor data ranges (for normalization)
ACCEL_RANGE = (-20, 20)  # m/s²
GYRO_RANGE = (-10, 10)   # rad/s
SPEED_RANGE = (0, 150)   # km/h


# ==================== PERFORMANCE CONSTANTS ====================

# Target performance metrics
TARGET_FPS = 15
MAX_LATENCY_MS = 500
MIN_FACE_CONFIDENCE = 0.5

# Processing batch sizes
INFERENCE_BATCH_SIZE = 1  # Real-time inference


# ==================== FILE EXTENSIONS ====================

MODEL_EXTENSIONS = ['.h5', '.pkl', '.json', '.pb']
DATA_EXTENSIONS = ['.csv', '.npy', '.npz', '.json']
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp']
VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov']
AUDIO_EXTENSIONS = ['.wav', '.mp3', '.ogg']


# ==================== KAGGLE DATASET IDENTIFIERS ====================

KAGGLE_DATASETS = {
    'state_farm': 'c/state-farm-distracted-driver-detection',
    'uah_driveset': 'outofskills/uah-driveset-v1',
    'us_accidents': 'sobhanmoosavi/us-accidents',
    'drowsiness': 'dheerajperumandla/drowsiness-dataset'
}


# ==================== SYSTEM MESSAGES ====================

class SystemMessages:
    """System messages and notifications"""
    
    # Startup messages
    SYSTEM_STARTING = "🚗 DriveWise System Starting..."
    SYSTEM_READY = "✅ DriveWise System Ready"
    
    # Model loading
    LOADING_MODELS = "📦 Loading AI models..."
    MODELS_LOADED = "✅ All models loaded successfully"
    
    # Camera
    CAMERA_STARTING = "📷 Initializing camera..."
    CAMERA_READY = "✅ Camera ready"
    CAMERA_ERROR = "❌ Camera error"
    
    # Session
    SESSION_STARTED = "▶️  Monitoring session started"
    SESSION_STOPPED = "⏹️  Monitoring session stopped"
    SESSION_PAUSED = "⏸️  Monitoring session paused"
    
    # Alerts
    DISTRACTION_DETECTED = "⚠️  Distraction detected"
    DROWSINESS_DETECTED = "😴 Drowsiness detected"
    OVERSPEEDING_DETECTED = "🚨 Overspeeding detected"
    HARSH_BRAKING_DETECTED = "⚠️  Harsh braking detected"
    
    # Reports
    GENERATING_REPORT = "📊 Generating session report..."
    REPORT_SAVED = "✅ Report saved successfully"


# ==================== VALIDATION CONSTANTS ====================

# Minimum session duration for valid report (seconds)
MIN_SESSION_DURATION = 60

# Maximum allowed missing data percentage
MAX_MISSING_DATA_PCT = 20

# Confidence thresholds
MIN_BEHAVIOR_CONFIDENCE = 0.6
MIN_DROWSINESS_CONFIDENCE = 0.7
MIN_RISK_CONFIDENCE = 0.5
