"""
Simple Kaggle Dataset Downloader

This script uses the Kaggle API to download datasets directly.
Run this script to download all required datasets for DriveWise.
"""

import os
import sys
from pathlib import Path

# Ensure kaggle is installed
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
except ImportError:
    print("❌ Kaggle package not found. Installing...")
    os.system("pip install kaggle")
    from kaggle.api.kaggle_api_extended import KaggleApi

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.core.config import Config
from src.core.utils import default_logger as logger


def download_datasets():
    """Download all datasets from Kaggle"""
    
    # Initialize Kaggle API
    api = KaggleApi()
    api.authenticate()
    
    logger.info("=" * 70)
    logger.info("🚀 DriveWise Dataset Download Starting")
    logger.info("=" * 70)
    logger.info("Total size: ~4.2 GB")
    logger.info("Estimated time: 30-60 minutes\n")
    
    # Create directories
    Config.ensure_directories()
    
    # 1. State Farm Distracted Driver Detection (Competition)
    logger.info("📥 1/4: Downloading State Farm Distracted Driver Detection (2.4 GB)")
    logger.info("   Competition: state-farm-distracted-driver-detection")
    
    try:
        # Note: You must accept competition rules on Kaggle website first
        api.competition_download_files(
            'state-farm-distracted-driver-detection',
            path=str(Config.STATE_FARM_DIR)
        )
        logger.info("   ✅ Downloaded State Farm dataset")
        
        # Unzip
        import zipfile
        zip_files = list(Config.STATE_FARM_DIR.glob('*.zip'))
        for zip_file in zip_files:
            logger.info(f"   📦 Extracting {zip_file.name}...")
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(Config.STATE_FARM_DIR)
            zip_file.unlink()
        logger.info("   ✅ Extracted State Farm dataset\n")
    except Exception as e:
        logger.error(f"   ❌ Failed to download State Farm: {e}")
        logger.warning("   ⚠️  You may need to accept competition rules at:")
        logger.warning("      https://www.kaggle.com/c/state-farm-distracted-driver-detection/rules\n")
    
    # 2. UAH-DriveSet
    logger.info("📥 2/4: Downloading UAH-DriveSet (400 MB)")
    logger.info("   Dataset: outofskills/uah-driveset-v1")
    
    try:
        api.dataset_download_files(
            'outofskills/uah-driveset-v1',
            path=str(Config.UAH_DRIVESET_DIR),
            unzip=True
        )
        logger.info("   ✅ Downloaded and extracted UAH-DriveSet\n")
    except Exception as e:
        logger.error(f"   ❌ Failed to download UAH-DriveSet: {e}\n")
    
    # 3. US Accidents
    logger.info("📥 3/4: Downloading US Accidents Dataset (1.5 GB)")
    logger.info("   Dataset: sobhanmoosavi/us-accidents")
    
    try:
        api.dataset_download_files(
            'sobhanmoosavi/us-accidents',
            path=str(Config.US_ACCIDENTS_DIR),
            unzip=True
        )
        logger.info("   ✅ Downloaded and extracted US Accidents\n")
    except Exception as e:
        logger.error(f"   ❌ Failed to download US Accidents: {e}\n")
    
    # 4. Drowsiness Detection (Optional)
    logger.info("📥 4/4: Downloading Drowsiness Detection Dataset (100 MB) [OPTIONAL]")
    logger.info("   Dataset: dheerajperumandla/drowsiness-dataset")
    
    try:
        api.dataset_download_files(
            'dheerajperumandla/drowsiness-dataset',
            path=str(Config.DROWSINESS_DIR),
            unzip=True
        )
        logger.info("   ✅ Downloaded and extracted Drowsiness dataset\n")
    except Exception as e:
        logger.error(f"   ❌ Failed to download Drowsiness dataset: {e}\n")
    
    logger.info("=" * 70)
    logger.info("✅ Dataset Download Complete!")
    logger.info("=" * 70)
    
    # Verify datasets
    verify_datasets()


def verify_datasets():
    """Verify that datasets were downloaded correctly"""
    logger.info("\n🔍 Verifying datasets...")
    
    checks = {
        'State Farm': Config.STATE_FARM_DIR / 'imgs' / 'train',
        'UAH-DriveSet GPS': Config.UAH_DRIVESET_DIR / 'RAW_GPS',
        'US Accidents': Config.US_ACCIDENTS_DIR,
        'Drowsiness': Config.DROWSINESS_DIR
    }
    
    all_good = True
    for name, path in checks.items():
        if path.exists() and any(path.iterdir()):
            logger.info(f"   ✅ {name}: Found")
        else:
            logger.warning(f"   ❌ {name}: Missing or empty")
            all_good = False
    
    if all_good:
        logger.info("\n✅ All datasets verified successfully!")
        logger.info("\n🎯 Next steps:")
        logger.info("   1. Run: python src/run_training.py")
        logger.info("   2. Or start with: streamlit run src/run_dashboard.py")
    else:
        logger.warning("\n⚠️  Some datasets are missing.")
        logger.warning("   Please check the error messages above.")
        logger.warning("   For State Farm, ensure you've accepted the competition rules:")
        logger.warning("   https://www.kaggle.com/c/state-farm-distracted-driver-detection/rules")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Download DriveWise datasets from Kaggle')
    parser.add_argument('--verify-only', action='store_true', help='Only verify datasets')
    
    args = parser.parse_args()
    
    if args.verify_only:
        verify_datasets()
    else:
        download_datasets()
