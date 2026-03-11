# IPR automatic extraction

# Automatically Classifying and Extracting Ice Layers and Bedrock Interfaces from IPR Data

This repository contains the source code, pre-trained models, and sample data for our research on the simultaneous extraction of internal ice layers and ice-bedrock interfaces at Dome A, Antarctica.

## 1. Project Overview
This project proposes a U-Net-based pipeline that integrates **Instantaneous Phase** analysis to enhance the extraction of low-contrast englacial structures.

Key features:
- Phase-driven feature enhancement.
- Roughness-based discriminator for feature classification.
- Morphological post-processing for layer continuity.

## 2. Repository Structure
- `nets/`: Contains the U-Net architecture.
- `weights/`: Predict weights for the U-Net layer extractor (.pth files).
- `test_imgs/`: Folder containing sample synthetic and field IPR profiles for testing.
- `utils/`: Scripts for instantaneous phase computation and morphological filtering.
- `predict.py`: A minimal runnable script to reproduce extraction results on sample data.

## 3. Operational Reproducibility
### Prerequisites
- Python 3.8+
- PyTorch 2.0+
- NumPy, OpenCV (`opencv-python`), Pillow, Scikit-image, Matplotlib, tqdm

### Quick Start
To quickly start extracting ice layers and bedrock interfaces from IPR profiles:

1. Place your target IPR profile images into the `test_imgs/` directory.
2. Ensure the pre-trained weights are placed in the `weights/` directory.
3. Run the prediction script to perform automated batch inference, morphological post-processing, and coordinate axes plotting:

```bash
python predict.py