# Structural Damage Detection & Assessment System

A comprehensive deep learning system for automated detection and severity classification of post-earthquake structural damage using YOLOv8 and EfficientNet-B0.

## Overview

This project combines **object detection** (YOLO) for locating damage regions with **severity classification** (EfficientNet) to assess the extent of structural damage in ground-level building images. The system handles significant class imbalance across 7 damage categories and provides real-world deployment capabilities.

## Dataset & Model Weights

### Dataset
**5,424 ground-level images** with multi-task annotations:
- **2,736 damage images** across 7 damage categories
- **2,688 no-damage reference images**
- **6,929 YOLO-format annotations** with bounding boxes
- **Severity labels** for each damage region

📥 **Download Dataset**: [Kaggle - Images of Structures for Damage Assessment](https://www.kaggle.com/datasets/muhammadzamanzahid/images-of-structures-for-damage-assessment)

### Pre-trained Weights
Download the model checkpoints from Google Drive and place them in the respective folders:

| Model | Contents | Link |
|-------|----------|------|
| **EfficientNet Checkpoints** | Best `.keras` + epoch checkpoints | [Download](https://drive.google.com/drive/folders/17lui74a27-qmTwMwSSKGLMqjwwyCJcRF?usp=drive_link) |
| **YOLO Checkpoints** | Training checkpoints (all epochs) | [Download](https://drive.google.com/drive/folders/1GE0-jH-72Wn8W1yydRQExZwB9TsG6wJX?usp=drive_link) |
| **YOLO Final Model** | Best weights + deployment files | [Download](https://drive.google.com/drive/folders/1zUHq56QSWgFyZNzJpxth6Pdves_OTcDm?usp=drive_link) |

### Damage Categories
1. **Cracks** (3,468 annotations) - 50.2%
2. **Spalling** (3,171 annotations) - 45.9%
3. **Corrosion/Exposed Rebar** (1,444 annotations) - 20.9%
4. **Leaching** (761 annotations) - 11.0%
5. **Debris** (555 annotations) - 8.0%
6. **Other Damage** (394 annotations) - 5.7%
7. **Non-Structural Damage** (136 annotations) - 2.0%

## Key Features

✅ **Multi-Task Learning** - Detection + Classification in one pipeline  
✅ **Imbalanced Learning** - Handles 25.5x class imbalance (Cracks vs Non-Structural)  
✅ **Production Ready** - Temperature scaling calibration for reliable predictions  
✅ **Uncertainty Estimation** - MC Dropout for confidence-based filtering  
✅ **YOLO Compatible** - Standard format annotations for easy integration  


## Installation

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```


## Performance Metrics

| Metric | YOLO | EfficientNet |
|--------|------|--------------|
| **Accuracy** | mAP@0.5: 0.6-0.8 | 86.7% |
| **Precision** | variable | Improved with calibration |
| **Recall** | variable | 65-70% (Severe/Critical) |
| **Training Time** | ~2-3 hours | ~45 minutes |

## Project Structure

```
damage-assessment/
├── YOLOv8s_damageDetection_finalRun/
│   ├── yolo_damage_detection.ipynb
│   └── YOLO_Checkpoints/
├── EfficientNet_damageAssessment_finalRun/
│   ├── efficientNet_severity_classifier.ipynb
│   └── EfficientNetB0_Checkpoints/
├── inference.py
├── predict_utils.py
└── requirements.txt
```

## Key Innovations

🔧 **Temperature Scaling** - Fixes overconfident "Critical" predictions  
🎯 **70% Confidence Threshold** - Rejects uncertain predictions  
📊 **MC Dropout** - Robust uncertainty estimation with 10 forward passes  
⚖️ **Class Weights + Augmentation** - Handles 25.5x class imbalance  

## Results & Validation

- **Severity 3 Detection**: 40% → 65-70% recall (with enhancements)
- **False "Critical"**: 80-90% → 10-20% (with calibration)
- **Uncertain Flags**: 40-50% of ambiguous cases caught
- **Training Speed**: 2-3x faster with mixed precision


**Last Updated**: March 2026  
**Framework**: TensorFlow 2.19 + PyTorch + Ultralytics  
**GPU Tested**: NVIDIA L4, A100
