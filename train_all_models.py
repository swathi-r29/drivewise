"""
Quick Training Script

Trains all models in sequence with progress tracking.
Use this for automated training of all DriveWise models.
"""

import sys
from pathlib import Path
import time

# Add src to path
sys.path.append(str(Path(__file__).parent))

from core.config import Config
from core.utils import default_logger as logger


def train_all_models():
    """Train all DriveWise models in sequence"""
    
    logger.info("=" * 70)
    logger.info("🚀 DriveWise Model Training Pipeline")
    logger.info("=" * 70)
    logger.info("\nThis will train all models in sequence:")
    logger.info("  1. Behavior Classifier (MobileNetV2) - ~2-3 hours")
    logger.info("  2. Drowsiness Detector (LSTM) - ~1 hour")
    logger.info("  3. Driving Style Classifier (LSTM) - ~1 hour")
    logger.info("  4. Risk Predictor (Ensemble) - ~30 min")
    logger.info("\nTotal estimated time: ~5 hours on CPU\n")
    
    # Ensure directories exist
    Config.ensure_directories()
    
    start_time = time.time()
    
    # 1. Train Behavior Classifier
    logger.info("\n" + "=" * 70)
    logger.info("📊 Step 1/4: Training Behavior Classifier")
    logger.info("=" * 70)
    
    try:
        from models.train_behavior_classifier import train_behavior_classifier
        model1, history1 = train_behavior_classifier(epochs=50)
        
        if model1 is None:
            logger.error("❌ Behavior classifier training failed!")
            return
        
        logger.info("✅ Behavior classifier training complete!")
        
    except Exception as e:
        logger.error(f"❌ Failed to train behavior classifier: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 2. Train Drowsiness Detector (placeholder - needs implementation)
    logger.info("\n" + "=" * 70)
    logger.info("📊 Step 2/4: Training Drowsiness Detector")
    logger.info("=" * 70)
    logger.info("⏭️  Skipping (LSTM implementation pending)")
    
    # 3. Train Driving Style Classifier (placeholder - needs implementation)
    logger.info("\n" + "=" * 70)
    logger.info("📊 Step 3/4: Training Driving Style Classifier")
    logger.info("=" * 70)
    logger.info("⏭️  Skipping (LSTM implementation pending)")
    
    # 4. Train Risk Predictor (placeholder - needs implementation)
    logger.info("\n" + "=" * 70)
    logger.info("📊 Step 4/4: Training Risk Predictor")
    logger.info("=" * 70)
    logger.info("⏭️  Skipping (Ensemble implementation pending)")
    
    # Summary
    elapsed = time.time() - start_time
    logger.info("\n" + "=" * 70)
    logger.info("✅ Training Pipeline Complete!")
    logger.info("=" * 70)
    logger.info(f"Total time: {elapsed/3600:.2f} hours")
    logger.info(f"\nModels saved to: {Config.MODELS_DIR}")
    logger.info("\n🎯 Next steps:")
    logger.info("  1. Test models: python test_vision_system.py")
    logger.info("  2. Launch dashboard: streamlit run src/run_dashboard.py")


if __name__ == "__main__":
    train_all_models()
