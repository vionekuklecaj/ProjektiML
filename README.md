# Salient Object Detection Using U-Net

A deep learning project implementing a U-Net architecture for Salient Object Detection (SOD),
trained on the DUTS benchmark dataset. Includes a full training and evaluation pipeline,
along with an interactive Streamlit web application for real-time inference.


## Project Structure

ProjektiML/
├── data_loader.py       - DUTS dataset loader with preprocessing
├── sod_model.py         - U-Net model architecture
├── train.py             - Model training script
├── evaluate.py          - Evaluation script with metrics and visualizations
├── app.py               - Streamlit demo application
├── requirements.txt     - Python dependencies
└── README.md


## Setup

1. Clone the repository

    git clone 
    cd ProjektiML

2. Create and activate a virtual environment

    python -m venv venv
    venv\Scripts\activate        (Windows)
    source venv/bin/activate     (macOS/Linux)

3. Install dependencies

    pip install -r requirements.txt


## Dataset

This project uses the DUTS Dataset, the standard benchmark for salient object detection.
Download it from: http://saliencydetection.net/duts/

After downloading, place it in the project folder as follows:

DUTS/
├── DUTS-TR/
│   ├── DUTS-TR-Image/
│   └── DUTS-TR-Mask/
└── DUTS-TE/
    ├── DUTS-TE-Image/
    └── DUTS-TE-Mask/


## Usage

Train the model:
    python train.py

Evaluate the model:
    python evaluate.py

Run the demo application:
    streamlit run app.py


## Training Configuration

    Image Size      : 224 x 224
    Batch Size      : 16
    Epochs          : 20
    Learning Rate   : 0.0001
    Optimizer       : Adam
    Loss Function   : Binary Cross-Entropy
    LR Scheduler    : StepLR (step=10, gamma=0.5)

The best model is saved to checkpoints/model_best.pth.
Checkpoints are also saved every 10 epochs.


## Evaluation Metrics

    MAE       : 0.0935
    Precision : 0.7510
    Recall    : 0.6980
    F1-Score  : 0.7158
    IoU       : 0.5574
    Accuracy  : 0.9134

Visual outputs including sample prediction grids and metric charts
are saved to the outputs/ folder after running evaluate.py.


## Author

Vione Kuklecaj

