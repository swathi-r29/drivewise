"""
Behavior Classifier Training Script

Trains MobileNetV2 CNN on State Farm distracted driver dataset.
10 classes: safe driving + 9 distraction types.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce TensorFlow logging

import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
import sys
from sklearn.model_selection import train_test_split
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.constants import NUM_BEHAVIOR_CLASSES, STATE_FARM_CLASSES
from core.utils import default_logger as logger
from data.data_loader import DataLoader
from vision.behavior_classifier import BehaviorClassifier


def create_data_augmentation():
    """Create data augmentation pipeline"""
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.1),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomBrightness(0.2),
    ])


def train_behavior_classifier(
    epochs: int = Config.BEHAVIOR_EPOCHS,
    batch_size: int = Config.BEHAVIOR_BATCH_SIZE,
    validation_split: float = 0.2,
    use_augmentation: bool = True
):
    """
    Train behavior classifier on State Farm dataset
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size
        validation_split: Validation split ratio
        use_augmentation: Whether to use data augmentation
    """
    logger.info("=" * 70)
    logger.info("🚀 Behavior Classifier Training")
    logger.info("=" * 70)
    
    # 1. Load dataset
    logger.info("\n📥 Loading State Farm dataset...")
    loader = DataLoader()
    
    try:
        images, labels, filenames = loader.load_state_farm_dataset(split='train')
        
        if len(images) == 0:
            logger.error("❌ No images loaded! Check dataset directory.")
            logger.error(f"Expected location: {Config.STATE_FARM_DIR}")
            return
        
        logger.info(f"✅ Loaded {len(images)} images")
        logger.info(f"   Image shape: {images[0].shape}")
        logger.info(f"   Classes: {NUM_BEHAVIOR_CLASSES}")
        
    except Exception as e:
        logger.error(f"❌ Failed to load dataset: {e}")
        return
    
    # 2. Split into train/validation
    logger.info(f"\n📊 Splitting data ({int((1-validation_split)*100)}% train, {int(validation_split*100)}% val)...")
    X_train, X_val, y_train, y_val = train_test_split(
        images, labels,
        test_size=validation_split,
        stratify=labels,
        random_state=42
    )
    
    logger.info(f"   Training samples: {len(X_train)}")
    logger.info(f"   Validation samples: {len(X_val)}")
    
    # 3. Build model
    logger.info("\n🏗️  Building MobileNetV2 model...")
    model = BehaviorClassifier.build_model(input_shape=(*Config.IMG_SIZE, 3))
    
    logger.info(f"   Total parameters: {model.count_params():,}")
    logger.info(f"   Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")
    
    # 4. Setup callbacks
    logger.info("\n⚙️  Setting up training callbacks...")
    
    callbacks = [
        # Model checkpoint
        keras.callbacks.ModelCheckpoint(
            str(Config.BEHAVIOR_MODEL_PATH),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        
        # Early stopping
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate on plateau
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        
        # TensorBoard logging
        keras.callbacks.TensorBoard(
            log_dir=str(Config.LOGS_DIR / f'behavior_{datetime.now().strftime("%Y%m%d_%H%M%S")}'),
            histogram_freq=1
        )
    ]
    
    # 5. Create data augmentation
    if use_augmentation:
        logger.info("   ✅ Data augmentation enabled")
        augmentation = create_data_augmentation()
        
        # Apply augmentation to training data
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_dataset = train_dataset.shuffle(1000).batch(batch_size)
        train_dataset = train_dataset.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
    else:
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_dataset = train_dataset.shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    # Validation dataset (no augmentation)
    val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    val_dataset = val_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    # 6. Train model
    logger.info(f"\n🎯 Starting training ({epochs} epochs, batch size {batch_size})...")
    logger.info("   This may take 2-3 hours on CPU...\n")
    
    try:
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        # 7. Evaluate model
        logger.info("\n📊 Evaluating model...")
        val_loss, val_accuracy = model.evaluate(val_dataset, verbose=0)
        
        logger.info("=" * 70)
        logger.info("✅ Training Complete!")
        logger.info("=" * 70)
        logger.info(f"Final Validation Accuracy: {val_accuracy:.2%}")
        logger.info(f"Final Validation Loss: {val_loss:.4f}")
        logger.info(f"Model saved to: {Config.BEHAVIOR_MODEL_PATH}")
        
        # 8. Save training history
        history_path = Config.MODELS_DIR / 'behavior_training_history.npz'
        np.savez(
            history_path,
            accuracy=history.history['accuracy'],
            val_accuracy=history.history['val_accuracy'],
            loss=history.history['loss'],
            val_loss=history.history['val_loss']
        )
        logger.info(f"Training history saved to: {history_path}")
        
        # 9. Print class-wise performance
        logger.info("\n📈 Generating predictions for class-wise analysis...")
        y_pred = model.predict(val_dataset, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        logger.info("\nClass-wise Accuracy:")
        for i, class_name in enumerate(STATE_FARM_CLASSES):
            mask = y_val == i
            if mask.sum() > 0:
                class_acc = (y_pred_classes[mask] == i).mean()
                logger.info(f"  {class_name}: {class_acc:.2%} ({mask.sum()} samples)")
        
        return model, history
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train behavior classifier')
    parser.add_argument('--epochs', type=int, default=Config.BEHAVIOR_EPOCHS, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=Config.BEHAVIOR_BATCH_SIZE, help='Batch size')
    parser.add_argument('--no-augmentation', action='store_true', help='Disable data augmentation')
    
    args = parser.parse_args()
    
    # Ensure directories exist
    Config.ensure_directories()
    
    # Train model
    train_behavior_classifier(
        epochs=args.epochs,
        batch_size=args.batch_size,
        use_augmentation=not args.no_augmentation
    )
