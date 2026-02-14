# DriveWise - AI-Powered Driver Safety Monitoring System

![DriveWise Logo](assets/images/logo.png)

## 🚗 Overview

DriveWise is a comprehensive, real-time driver behavior monitoring system that prevents accidents by combining computer vision, vehicle dynamics analysis, and environmental context awareness. The system operates entirely on edge devices using webcam input and dataset-driven sensor simulations, requiring no physical IoT sensors or cloud connectivity.

## ✨ Key Features

- **🎯 8 Distraction Types Detection**: Phone usage, texting, drinking, grooming, reaching behind, talking to passenger
- **😴 Drowsiness Monitoring**: Eye closure (EAR), yawning (MAR), head nodding detection
- **🚦 Vehicle Dynamics Analysis**: Overspeeding, harsh braking/acceleration, erratic steering (from dataset simulation)
- **🌦️ Environmental Context**: Time of day, weather conditions, road type risk adjustments
- **⚠️ Progressive Alerts**: Audio and visual warnings escalating with risk level
- **📊 Comprehensive Analytics**: Real-time dashboard, session reports, driving score (0-100)
- **🎯 Risk Prediction**: Multi-modal risk fusion with accident probability (0-100%)
- **⚡ Edge Deployment**: Runs on laptop CPU, optimized for Raspberry Pi/Jetson Nano

## 🏗️ System Architecture

```
Webcam Feed → Vision Processing → Behavior Detection
                                ↓
Dataset Sensors → Sensor Analysis → Vehicle Dynamics
                                ↓
Environmental Context → Risk Calculation → Alerts + Dashboard
```

## 📋 Requirements

### Hardware
- Webcam (built-in or USB)
- CPU: Intel Core i5 or better (GPU optional but recommended)
- RAM: 8GB minimum, 16GB recommended
- Storage: 10GB free space (5GB for datasets, 5GB for models/outputs)

### Software
- Python 3.8 or higher
- Windows 10/11, Linux, or macOS
- Kaggle account (for dataset downloads)

## 🚀 Quick Start

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/drivewise.git
cd drivewise
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: TensorFlow installation may take 5-10 minutes. For GPU support, install `tensorflow-gpu` instead.

### 4. Set Up Kaggle API

1. Go to [Kaggle Account Settings](https://www.kaggle.com/account)
2. Scroll to "API" section
3. Click "Create New API Token"
4. This downloads `kaggle.json`
5. Move it to:
   - Windows: `C:\Users\<YourUsername>\.kaggle\kaggle.json`
   - Linux/Mac: `~/.kaggle/kaggle.json`

### 5. Download Datasets

```bash
python download_datasets.py
```

This will download ~4.2GB of data:
- State Farm Distracted Driver Detection (2.4GB)
- UAH-DriveSet Vehicle Sensor Data (400MB)
- US Accidents Dataset (1.5GB)
- Drowsiness Detection Dataset (100MB) [optional]

**Estimated time**: 30-60 minutes depending on internet speed

### 6. Train Models

```bash
python src/run_training.py
```

This trains all AI models:
- Behavior classifier (MobileNetV2)
- Drowsiness detector (LSTM)
- Driving style classifier (LSTM)
- Risk predictor (Ensemble)

**Estimated time**: 2-4 hours on CPU, 30-60 minutes on GPU

### 7. Run System

```bash
# Launch Streamlit dashboard
streamlit run src/run_dashboard.py

# Or run with OpenCV display
python src/realtime_monitor.py
```

## 📊 Datasets Used

| Dataset | Size | Purpose | Source |
|---------|------|---------|--------|
| State Farm Distracted Driver | 2.4GB | Behavior classification | [Kaggle Competition](https://www.kaggle.com/c/state-farm-distracted-driver-detection) |
| UAH-DriveSet | 400MB | Vehicle dynamics, sensor simulation | [Kaggle Dataset](https://www.kaggle.com/datasets/outofskills/uah-driveset-v1) |
| US Accidents | 1.5GB | Environmental risk patterns | [Kaggle Dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents) |
| Drowsiness Detection | 100MB | Eye/yawn detection (optional) | [Kaggle Dataset](https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset) |

## 🎯 How It Works

### 1. Vision Analysis
- **Face Detection**: MediaPipe Face Mesh (468 landmarks)
- **Eye Tracking**: Calculate Eye Aspect Ratio (EAR < 0.25 = drowsy)
- **Yawn Detection**: Calculate Mouth Aspect Ratio (MAR > 0.6 = yawning)
- **Behavior Classification**: MobileNetV2 CNN (8 distraction classes)

### 2. Sensor Simulation
- **Data Source**: UAH-DriveSet real driving data
- **Replay Mode**: Simulates GPS, accelerometer, gyroscope in real-time
- **Detection**: Harsh braking (<-3 m/s²), harsh acceleration (>2.5 m/s²), erratic steering

### 3. Risk Calculation
- **Behavior Risk**: 50% weight (phone: 80, drowsy: 90, safe: 10)
- **Vehicle Risk**: 30% weight (overspeeding: +30, harsh braking: +40)
- **Environmental Risk**: 20% weight (night: 1.5x, rain: 1.3x, fog: 1.8x)
- **Final Score**: 0-100 (LOW/MEDIUM/HIGH/CRITICAL)

### 4. Alert System
- **Medium Risk (31-60)**: Gentle beep + yellow overlay
- **High Risk (61-80)**: Warning beep + orange overlay + text
- **Critical Risk (81-100)**: Loud alarm + red overlay + flashing

## 📁 Project Structure

```
DriveWise/
├── data/                    # Datasets
│   ├── raw/                 # Downloaded datasets
│   ├── processed/           # Preprocessed data
│   └── simulation/          # Sensor replay sequences
├── models/                  # Trained models
│   ├── behavior_detector_mobilenetv2.h5
│   ├── drowsiness_detector_lstm.h5
│   ├── driving_style_classifier_lstm.h5
│   └── risk_predictor_ensemble.pkl
├── src/                     # Source code
│   ├── core/                # Config, constants, utils
│   ├── data/                # Data loading, preprocessing
│   ├── vision/              # Computer vision modules
│   ├── sensors/             # Sensor analysis (simulated)
│   ├── environment/         # Environmental context
│   ├── risk/                # Risk calculation
│   ├── alerts/              # Alert system
│   ├── analytics/           # Analytics and reporting
│   ├── ui/                  # User interface
│   └── models/              # Model training scripts
├── assets/                  # Sounds, images, icons
├── outputs/                 # Logs, reports, recordings
├── tests/                   # Unit and integration tests
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🎮 Usage

### Start Monitoring Session

1. Launch dashboard: `streamlit run src/run_dashboard.py`
2. Click "Start Session"
3. System begins monitoring via webcam
4. Sensor data simulated from UAH-DriveSet
5. Real-time risk score and alerts displayed

### View Session Report

After stopping session:
- Driving score (0-100)
- Behavior breakdown (% time in each state)
- Risk timeline graph
- Violation count
- Safety recommendations
- PDF report generated in `outputs/reports/`

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Test specific component
pytest tests/test_face_detection.py -v

# Performance benchmark
python tests/performance_benchmark.py
```

**Expected Performance**:
- FPS: >15 on CPU, >30 on GPU
- Latency: <500ms total pipeline
- Behavior accuracy: >90%
- Drowsiness accuracy: >92%

## 🔧 Configuration

Edit `src/core/config.py` to customize:
- Detection thresholds (EAR, MAR, speed limits)
- Risk weights (behavior: 50%, vehicle: 30%, environment: 20%)
- Alert settings (volume, cooldown)
- Model hyperparameters

## 📊 Performance Metrics

| Metric | Target | Achieved |
|--------|--------|----------|
| FPS (CPU) | >15 | TBD |
| Total Latency | <500ms | TBD |
| Behavior Accuracy | >90% | TBD |
| Drowsiness Accuracy | >92% | TBD |
| Driving Style Accuracy | >85% | TBD |

## 🐛 Troubleshooting

### Webcam Not Working
```bash
python test_setup.py
```
If webcam fails, check:
- Camera permissions
- Other apps using camera
- Try different `CAMERA_INDEX` in config.py

### Kaggle Download Fails
- Verify `kaggle.json` is in correct location
- Check Kaggle API credentials
- Ensure you've accepted competition rules (for State Farm dataset)

### Out of Memory During Training
- Reduce batch size in `config.py`
- Use CPU instead of GPU
- Train models one at a time

### Low FPS
- Reduce camera resolution
- Use GPU if available
- Disable unnecessary features

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **State Farm**: Distracted driver dataset
- **UAH**: DriveSet vehicle sensor data
- **Sobhan Moosavi**: US Accidents dataset
- **MediaPipe**: Face mesh technology
- **TensorFlow**: Deep learning framework

## 📧 Contact

- **Project**: DriveWise
- **Author**: Your Name
- **Email**: your.email@example.com
- **GitHub**: [@yourusername](https://github.com/yourusername)

## 🎯 Roadmap

- [ ] Mobile app (iOS/Android)
- [ ] Real-time cloud sync (optional)
- [ ] Multi-driver support
- [ ] Integration with OBD-II devices
- [ ] Voice alerts
- [ ] Gamification (achievements, leaderboards)

---

**⚠️ Disclaimer**: DriveWise is a research/educational project. It should NOT be used as the sole safety system in a vehicle. Always follow traffic laws and drive responsibly.
