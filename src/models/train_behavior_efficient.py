"""
Memory-Efficient Behavior Classifier Training

Uses TensorFlow's ImageDataGenerator to load images on-the-fly
instead of loading everything into memory.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from pathlib import Path
import sys
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from core.config import Config
from core.utils import default_logger as logger


def train_behavior_classifier_efficient(
    epochs: int = 50,
    batch_size: int = 32,
    validation_split: float = 0.2
):
    """
    Train behavior classifier using memory-efficient data loading
    """
    logger.info("=" * 70)
    logger.info("🚀 Behavior Classifier Training (Memory-Efficient)")
    logger.info("=" * 70)
    
    # Dataset path
    train_dir = Config.STATE_FARM_DIR / 'imgs' / 'train'
    
    if not train_dir.exists():
        logger.error(f"❌ Dataset directory not found: {train_dir}")
        return
    
    logger.info(f"\n📁 Dataset directory: {train_dir}")
    
    # Count images
    total_images = sum(len(list((train_dir / f'c{i}').glob('*.jpg'))) for i in range(10))
    logger.info(f"📊 Total images: {total_images}")
    
    # Create data generators
    logger.info("\n🔄 Creating data generators...")
    
    # Training data generator with augmentation
    train_datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        brightness_range=[0.8, 1.2]
    )
    
    # Validation data generator (no augmentation)
    val_datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        str(train_dir),
        target_size=Config.IMG_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    # Validation generator
    val_generator = val_datagen.flow_from_directory(
        str(train_dir),
        target_size=Config.IMG_SIZE,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    logger.info(f"✅ Training samples: {train_generator.samples}")
    logger.info(f"✅ Validation samples: {val_generator.samples}")
    logger.info(f"   Classes: {train_generator.num_classes}")
    
    # Build model
    logger.info("\n🏗️  Building MobileNetV2 model...")
    
    base_model = keras.applications.MobileNetV2(
        input_shape=(*Config.IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Build full model
    model = keras.Sequential([
        base_model,
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(10, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    logger.info(f"   Total parameters: {model.count_params():,}")
    
    # Setup callbacks
    logger.info("\n⚙️  Setting up callbacks...")
    
    Config.ensure_directories()
    
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(Config.BEHAVIOR_MODEL_PATH),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.CSVLogger(
            str(Config.LOGS_DIR / f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
        )
    ]
    
    # Train model
    logger.info(f"\n🎯 Starting training ({epochs} epochs, batch size {batch_size})...")
    logger.info("   This will take approximately 2-3 hours on CPU...\n")
    
    try:
        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        logger.info("\n📊 Evaluating model...")
        val_loss, val_accuracy = model.evaluate(val_generator, verbose=0)
        
        logger.info("=" * 70)
        logger.info("✅ Training Complete!")
        logger.info("=" * 70)
        logger.info(f"Final Validation Accuracy: {val_accuracy:.2%}")
        logger.info(f"Final Validation Loss: {val_loss:.4f}")
        logger.info(f"Model saved to: {Config.BEHAVIOR_MODEL_PATH}")
        
        return model, history
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train behavior classifier (memory-efficient)')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    
    args = parser.parse_args()
    
    # Train model
    train_behavior_classifier_efficient(
        epochs=args.epochs,
        batch_size=args.batch_size
    )
