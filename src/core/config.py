"""
DriveWise System Configuration

This module contains all system-wide configuration parameters including:
- File paths for data, models, and outputs
- Model hyperparameters
- Detection thresholds
- Risk scoring weights
- Alert settings
"""

import os
from pathlib import Path
from typing import Dict, Any

class Config:
    """Central configuration class for DriveWise system"""
    
    # ==================== PROJECT PATHS ====================
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    
    # Data directories
    DATA_DIR = PROJECT_ROOT / "data"
    DATA_RAW_DIR = DATA_DIR / "raw"
    DATA_PROCESSED_DIR = DATA_DIR / "processed"
    DATA_SIMULATION_DIR = DATA_DIR / "simulation"
    
    # Dataset-specific paths
    STATE_FARM_DIR = DATA_RAW_DIR / "state_farm_distraction" / "state-farm-distracted-driver-detection"
    UAH_DRIVESET_DIR = DATA_RAW_DIR / "uah_driveset"
    US_ACCIDENTS_DIR = DATA_RAW_DIR / "us_accidents"
    DROWSINESS_DIR = DATA_RAW_DIR / "drowsiness_detection"
    
    # Model directories
    MODELS_DIR = PROJECT_ROOT / "models"
    CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
    PRETRAINED_DIR = MODELS_DIR / "pretrained"
    
    # Output directories
    OUTPUTS_DIR = PROJECT_ROOT / "outputs"
    LOGS_DIR = OUTPUTS_DIR / "logs"
    REPORTS_DIR = OUTPUTS_DIR / "reports"
    RECORDINGS_DIR = OUTPUTS_DIR / "recordings"
    ANALYTICS_DIR = OUTPUTS_DIR / "analytics"
    
    # Asset directories
    ASSETS_DIR = PROJECT_ROOT / "assets"
    SOUNDS_DIR = ASSETS_DIR / "sounds"
    IMAGES_DIR = ASSETS_DIR / "images"
    
    # ==================== MODEL PATHS ====================
    BEHAVIOR_MODEL_PATH = MODELS_DIR / "behavior_detector_mobilenetv2.h5"
    DROWSINESS_MODEL_PATH = MODELS_DIR / "drowsiness_detector_lstm.h5"
    DRIVING_STYLE_MODEL_PATH = MODELS_DIR / "driving_style_classifier_lstm.h5"
    RISK_PREDICTOR_PATH = MODELS_DIR / "risk_predictor_ensemble.pkl"
    ACCIDENT_PREDICTOR_PATH = MODELS_DIR / "accident_predictor_xgboost.pkl"
    
    # ==================== VISION PARAMETERS ====================
    # Camera settings
    CAMERA_INDEX = 0
    CAMERA_WIDTH = 640
    CAMERA_HEIGHT = 480
    CAMERA_FPS = 30
    
    # Image processing
    IMG_SIZE = (224, 224)  # For behavior classification
    IMG_CHANNELS = 3
    
    # Face detection
    FACE_DETECTION_CONFIDENCE = 0.5
    MIN_FACE_SIZE = 50  # Minimum face size in pixels
    
    # ==================== DROWSINESS THRESHOLDS ====================
    # Eye Aspect Ratio (EAR)
    EAR_THRESHOLD = 0.25  # Below this = eyes closed
    EAR_CONSEC_FRAMES = 48  # ~1.6 seconds at 30 FPS
    EAR_ALERT_FRAMES = 60   # ~2 seconds for alert
    
    # Mouth Aspect Ratio (MAR)
    MAR_THRESHOLD = 0.6  # Above this = mouth open (yawn)
    MAR_CONSEC_FRAMES = 30  # ~1 second
    
    # Head pose thresholds (degrees)
    HEAD_PITCH_THRESHOLD = 20  # Head nodding down
    HEAD_YAW_THRESHOLD = 30    # Head turning sideways
    
    # ==================== SENSOR SIMULATION PARAMETERS ====================
    # Sensor data replay settings
    SENSOR_REPLAY_SPEED = 1.0  # 1.0 = real-time, 2.0 = 2x speed
    SENSOR_UPDATE_RATE = 10    # Hz (10 updates per second)
    
    # Vehicle dynamics thresholds
    HARSH_BRAKING_THRESHOLD = -3.0      # m/s² (deceleration)
    HARSH_ACCELERATION_THRESHOLD = 2.5  # m/s² (acceleration)
    ERRATIC_STEERING_VARIANCE = 15.0    # degrees variance
    
    # Speed limits by road type (km/h)
    SPEED_LIMITS = {
        'highway': 100,
        'city': 50,
        'residential': 40,
        'school_zone': 30
    }
    
    OVERSPEEDING_TOLERANCE = 5  # km/h over limit before violation
    
    # ==================== RISK CALCULATION PARAMETERS ====================
    # Risk score weights (must sum to 1.0)
    RISK_WEIGHTS = {
        'behavior': 0.50,      # Driver behavior (50%)
        'vehicle': 0.30,       # Vehicle dynamics (30%)
        'environment': 0.20    # Environmental factors (20%)
    }
    
    # Risk levels (0-100 scale)
    RISK_LEVELS = {
        'LOW': (0, 30),
        'MEDIUM': (31, 60),
        'HIGH': (61, 80),
        'CRITICAL': (81, 100)
    }
    
    # Behavior risk scores (0-100)
    BEHAVIOR_RISK_SCORES = {
        'safe_driving': 10,
        'phone_right': 80,
        'phone_left': 80,
        'texting': 85,
        'drinking': 70,
        'reaching_back': 75,
        'grooming': 60,
        'talking_passenger': 40,
        'drowsy': 90,
        'microsleep': 95
    }
    
    # Environmental risk multipliers
    ENV_RISK_MULTIPLIERS = {
        'time_of_day': {
            'morning': 1.0,
            'afternoon': 1.0,
            'evening': 1.2,
            'night': 1.5
        },
        'weather': {
            'clear': 1.0,
            'rain': 1.3,
            'fog': 1.8,
            'snow': 2.0
        },
        'traffic': {
            'light': 1.0,
            'moderate': 1.1,
            'heavy': 1.2
        }
    }
    
    # ==================== ALERT SYSTEM PARAMETERS ====================
    # Alert cooldown (seconds) - prevent alert spam
    ALERT_COOLDOWN = {
        'MEDIUM': 5,
        'HIGH': 3,
        'CRITICAL': 1
    }
    
    # Audio alert settings
    AUDIO_ENABLED = True
    AUDIO_VOLUME = 0.7  # 0.0 to 1.0
    
    # Alert sound files
    ALERT_SOUNDS = {
        'gentle': SOUNDS_DIR / "gentle_reminder.wav",
        'warning': SOUNDS_DIR / "moderate_warning.wav",
        'critical': SOUNDS_DIR / "critical_alert.wav"
    }
    
    # ==================== MODEL TRAINING PARAMETERS ====================
    # Behavior classifier
    BEHAVIOR_BATCH_SIZE = 32
    BEHAVIOR_EPOCHS = 50
    BEHAVIOR_LEARNING_RATE = 0.0001
    BEHAVIOR_EARLY_STOPPING_PATIENCE = 10
    
    # Drowsiness detector
    DROWSINESS_SEQUENCE_LENGTH = 30  # frames
    DROWSINESS_BATCH_SIZE = 64
    DROWSINESS_EPOCHS = 30
    DROWSINESS_LEARNING_RATE = 0.001
    
    # Driving style classifier
    DRIVING_STYLE_WINDOW_SIZE = 60  # seconds
    DRIVING_STYLE_BATCH_SIZE = 32
    DRIVING_STYLE_EPOCHS = 40
    DRIVING_STYLE_LEARNING_RATE = 0.001
    
    # Train/validation split
    TRAIN_VAL_SPLIT = 0.8  # 80% train, 20% validation
    
    # ==================== PERFORMANCE PARAMETERS ====================
    # Target performance metrics
    TARGET_FPS = 15
    MAX_LATENCY_MS = 500  # milliseconds
    
    # Processing optimization
    USE_GPU = True  # Use GPU if available
    NUM_THREADS = 4  # For CPU processing
    
    # ==================== ANALYTICS PARAMETERS ====================
    # Session tracking
    AUTO_SAVE_INTERVAL = 60  # seconds
    
    # Driving score calculation
    SCORE_DEDUCTIONS = {
        'phone_usage': 10,
        'texting': 15,
        'drowsy': 20,
        'harsh_braking': 5,
        'overspeeding': 8,
        'erratic_steering': 12
    }
    
    BASE_DRIVING_SCORE = 100  # Start with perfect score
    
    # ==================== LOGGING PARAMETERS ====================
    LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
    
    # ==================== HELPER METHODS ====================
    @classmethod
    def ensure_directories(cls):
        """Create all necessary directories if they don't exist"""
        directories = [
            cls.DATA_DIR, cls.DATA_RAW_DIR, cls.DATA_PROCESSED_DIR,
            cls.DATA_SIMULATION_DIR, cls.MODELS_DIR, cls.CHECKPOINTS_DIR,
            cls.PRETRAINED_DIR, cls.OUTPUTS_DIR, cls.LOGS_DIR,
            cls.REPORTS_DIR, cls.RECORDINGS_DIR, cls.ANALYTICS_DIR,
            cls.ASSETS_DIR, cls.SOUNDS_DIR, cls.IMAGES_DIR
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_risk_level(cls, risk_score: float) -> str:
        """Get risk level name from risk score"""
        for level, (min_score, max_score) in cls.RISK_LEVELS.items():
            if min_score <= risk_score <= max_score:
                return level
        return 'CRITICAL'  # Default to critical if out of range
    
    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        config_dict = {}
        for key, value in cls.__dict__.items():
            if not key.startswith('_') and not callable(value):
                if isinstance(value, Path):
                    config_dict[key] = str(value)
                else:
                    config_dict[key] = value
        return config_dict


# Create directories on import
Config.ensure_directories()
