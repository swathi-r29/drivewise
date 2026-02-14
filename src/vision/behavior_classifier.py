"""
Behavior Classifier Module

Classifies driver behavior using CNN (MobileNetV2).
Detects 10 classes: safe driving + 9 distraction types.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import BehaviorClass, NUM_BEHAVIOR_CLASSES
from core.utils import default_logger as logger


@dataclass
class BehaviorPrediction:
    """Result from behavior classification"""
    class_id: int
    class_name: str
    confidence: float
    is_distraction: bool


class BehaviorClassifier:
    """
    Behavior classification using MobileNetV2 CNN
    
    Classifies driver into 10 categories:
    - c0: Safe driving
    - c1-c9: Various distractions (phone, texting, drinking, etc.)
    """
    
    def __init__(self, model_path: Optional[Path] = None):
        """
        Initialize behavior classifier
        
        Args:
            model_path: Path to trained model (None = use default)
        """
        self.model_path = model_path or Config.BEHAVIOR_MODEL_PATH
        self.model = None
        self.is_loaded = False
        
        # Try to load model if it exists
        if self.model_path.exists():
            self.load_model()
        else:
            logger.warning(f"Model not found at {self.model_path}")
            logger.warning("Classifier will return dummy predictions until model is trained")
    
    def load_model(self):
        """Load trained model from disk"""
        try:
            import tensorflow as tf
            
            logger.info(f"Loading behavior model from {self.model_path}...")
            self.model = tf.keras.models.load_model(str(self.model_path))
            self.is_loaded = True
            logger.info("✅ Behavior model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.is_loaded = False
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for model input
        
        Args:
            frame: Input frame (BGR)
        
        Returns:
            Preprocessed frame ready for model
        """
        # Resize to model input size
        resized = cv2.resize(frame, Config.IMG_SIZE)
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0
        
        # Add batch dimension
        batched = np.expand_dims(normalized, axis=0)
        
        return batched
    
    def predict(self, frame: np.ndarray) -> BehaviorPrediction:
        """
        Predict driver behavior from frame
        
        Args:
            frame: Input frame (BGR)
        
        Returns:
            BehaviorPrediction with class and confidence
        """
        if not self.is_loaded:
            # Return dummy prediction if model not loaded
            return BehaviorPrediction(
                class_id=0,
                class_name="Safe Driving (Model Not Loaded)",
                confidence=0.0,
                is_distraction=False
            )
        
        # Preprocess frame
        input_data = self.preprocess_frame(frame)
        
        # Run inference
        predictions = self.model.predict(input_data, verbose=0)[0]
        
        # Get class with highest confidence
        class_id = int(np.argmax(predictions))
        confidence = float(predictions[class_id])
        
        # Get class name
        class_name = BehaviorClass.get_label(class_id)
        
        # Check if distraction
        is_distraction = BehaviorClass.is_distraction(class_id)
        
        return BehaviorPrediction(
            class_id=class_id,
            class_name=class_name,
            confidence=confidence,
            is_distraction=is_distraction
        )
    
    def predict_batch(self, frames: np.ndarray) -> list[BehaviorPrediction]:
        """
        Predict behavior for multiple frames
        
        Args:
            frames: Array of frames
        
        Returns:
            List of BehaviorPredictions
        """
        if not self.is_loaded:
            return [self.predict(frame) for frame in frames]
        
        # Preprocess all frames
        batch = np.array([self.preprocess_frame(frame)[0] for frame in frames])
        
        # Run batch inference
        predictions = self.model.predict(batch, verbose=0)
        
        # Convert to BehaviorPredictions
        results = []
        for pred in predictions:
            class_id = int(np.argmax(pred))
            confidence = float(pred[class_id])
            class_name = BehaviorClass.get_label(class_id)
            is_distraction = BehaviorClass.is_distraction(class_id)
            
            results.append(BehaviorPrediction(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                is_distraction=is_distraction
            ))
        
        return results
    
    def draw_prediction(
        self,
        frame: np.ndarray,
        prediction: BehaviorPrediction
    ) -> np.ndarray:
        """
        Draw prediction on frame
        
        Args:
            frame: Input frame
            prediction: BehaviorPrediction
        
        Returns:
            Frame with prediction drawn
        """
        # Choose color based on distraction
        color = (0, 0, 255) if prediction.is_distraction else (0, 255, 0)
        
        # Draw background rectangle
        cv2.rectangle(frame, (10, 180), (400, 250), (0, 0, 0), -1)
        
        # Draw class name
        cv2.putText(
            frame,
            f"Behavior: {prediction.class_name}",
            (20, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )
        
        # Draw confidence
        cv2.putText(
            frame,
            f"Confidence: {prediction.confidence:.2%}",
            (20, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
        
        return frame
    
    @staticmethod
    def build_model(input_shape: Tuple[int, int, int] = (224, 224, 3)):
        """
        Build MobileNetV2 model architecture
        
        Args:
            input_shape: Input image shape
        
        Returns:
            Compiled Keras model
        """
        import tensorflow as tf
        from tensorflow.keras import layers, models
        
        # Load MobileNetV2 base
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model
        base_model.trainable = False
        
        # Build model
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(NUM_BEHAVIOR_CLASSES, activation='softmax')
        ])
        
        # Compile
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=Config.BEHAVIOR_LEARNING_RATE),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model


# Convenience function
def classify_behavior(frame: np.ndarray) -> BehaviorPrediction:
    """
    Classify driver behavior in a single frame
    
    Args:
        frame: Input frame
    
    Returns:
        BehaviorPrediction
    """
    classifier = BehaviorClassifier()
    return classifier.predict(frame)
