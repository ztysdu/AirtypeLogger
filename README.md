# AirtypeLogger: How Short Keystrokes in Virtual Space Can Expose Your Semantic Input to Nearby Cameras

**AirtypeLogger** discusses how to infer the corresponding keys based on keystroke positions and temporal order when the input is semantically meaningful English text fragment such as 'fe and soun' (part of 'safe and sound'), the keyboard layout is known, but its size and position are unknown.

This repository contains the official implementation of **AirtypeLogger**. The implementation is divided into three main components:

1. **Preprocessing**: The initial data preparation stage.
2. **Air-Typing Event Detection**: A module responsible for identifying keystroke events.
3. **Keystroke Inference**: A module that infers the keystrokes.

Each component is contained in its own subfolder, with a `README.md` file that provides instructions for training and testing **AirtypeLogger**.

## Lines of Code Statistics

| Module | File | Lines |
|--------|------|------:|
| Keystroke Inference | `dataset.py` | 193 |
| Keystroke Inference | `keyboard_inference_model.py` | 85 |
| Keystroke Inference | `noise_distribution.py` | 16 |
| Keystroke Inference | `test_105.py` | 88 |
| Keystroke Inference | `test_angle.py` | 81 |
| Keystroke Inference | `train.py` | 90 |
| Keystroke Inference | `train_data_prepare.py` | 40 |
| **Keystroke Inference Total** | | **593** |
| Preprocessing | `anno.py` | 157 |
| Preprocessing | `plot_heatmap.py` | 105 |
| **Preprocessing Total** | | **262** |
