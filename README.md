# MediScanAI: AI-Based Biomedical Image Analysis for Chest X-rays

MediScanAI is an advanced medical diagnostic web application that leverages deep learning to automate the detection of pneumonia from digital chest X-ray images. By utilizing transfer learning and convolutional neural networks (CNNs), the system provides rapid, objective binary classification ("Normal" vs. "Pneumonia") alongside explainable **Grad-CAM heatmaps** to highlight clinical areas of interest, thereby enhancing diagnostic support for healthcare professionals.

---

## 🚀 Key Features

- **Automated Binary Classification:** Classifies chest X-rays into **Normal** or **Pneumonia** with high statistical confidence.
- **Explainable AI (Grad-CAM):** Overlays visual attention heatmaps (using the `block5_conv3` layer of VGG16) to show exactly where the model focuses its feature extraction (regions of opacity or lung congestion).
- **Interactive UI Dashboard:** Built with Streamlit, enabling seamless medical image uploads, metadata inputs (age, gender, clinical notes), and real-time visualization.
- **Automated Clinical Reporting:** Dynamically generates standardized medical-style diagnosis reports available for digital download as PDFs.

---

## 🏗️ System Architecture

The core architecture flows linearly from the user input through a deep-learning processing pipeline to multi-format outputs:

1. **User Interface (Streamlit):** Accepts chest X-ray image uploads (.jpg, .jpeg, .png) and structured patient information.
2. **Image Preprocessing:** Resizes raw inputs to a uniform $224 \times 224 \times 3$ resolution and normalizes pixel intensities to the $[0, 1]$ range.
3. **CNN Model Framework (TensorFlow/Keras):** Evaluates the preprocessed matrix using a fine-tuned VGG16 backbone network.
4. **Grad-CAM & Reporting Pipelines:** Parallel execution branches to generate focus heatmaps and compile structured diagnosis matrices.
5. **Output Display:** Rendered on screen and exportable via a PDF Report Generator.

---

## 📊 Dataset & Preprocessing

- **Source:** Kaggle Chest X-Ray Images (Pneumonia) Dataset.
- **Data Distribution:**
  - **Training Samples:** ~5,216 images
  - **Validation Samples:** ~16 images
  - **Testing Samples:** ~624 images
- **Class Balance Mitigation:** Addressed structural class imbalance (fewer "Normal" samples) using optimized class weighting coefficients during compilation.
- **Data Augmentation:** Configured via Keras `ImageDataGenerator` including random rotations, width/height shifts, zoom variations, and horizontal flips to reduce structural overfitting.

---

## 🧠 Model Architecture & Training

MediScanAI utilizes **Transfer Learning** with a modified **VGG16 architecture** initialized with pretrained ImageNet weights:

- **Feature Extractor:** Fixed VGG16 backbone with the **last 4 convolutional layers unfrozen** for localized domain fine-tuning.
- **Custom Top Layers:**
  - Flatten Layer
  - Dense Layer ($256$ Neurons, ReLU activation)
  - Dropout Regularization ($0.5$ probability rate)
  - Output Dense Layer ($1$ Neuron, Sigmoid activation for binary separation)
- **Hyperparameters:**
  - **Optimizer:** Adam
  - **Loss Function:** Binary Crossentropy
  - **Batch Size:** 32
  - **Training Duration:** 5 Epochs supported by `EarlyStopping` and `ModelCheckpoint` callbacks to restore the best performing weights.

---

## 📈 Evaluation & Performance

The model exhibits robust predictive performance on the unseen testing set ($624$ total evaluation samples):

### Classification Report
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** | 0.93 | 0.83 | 0.88 | 234 |
| **Pneumonia** | 0.90 | 0.96 | 0.93 | 390 |
| **Overall Accuracy** | | | **0.91** | **624** |

### Confusion Matrix Insights
- **True Normals (Correctly Identified):** 194
- **False Pneumonias (Type I Error):** 40
- **False Normals (Type II Error):** 14
- **True Pneumonias (Correctly Identified):** 376

---

## ⚙️ Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/MediScanAI.git
cd MediScanAI
```

### 2. Install Dependency Ecosystem
Ensure you have Python 3.10+ installed. Populate your environment using the required computer vision and deep learning frameworks:
```bash
pip install tensorflow streamlit opencv-python numpy matplotlib seaborn scikit-learn imbalanced-learn
```

### 3. Run the Local Web Server
Launch the Streamlit service host interface locally:
```bash
streamlit run app.py
```
Once initialized, view the application interface in your local browser environment:
- **Local URL:** `http://localhost:8501`
- **Network URL:** `http://192.168.18.93:8501`

---

## ⚠️ Challenges & Resolutions

- **Class Imbalance:** Handled natively using structural `class_weight` adjustments during the learning sequence to ensure non-biased classification borders.
- **Overfitting Tendencies:** Driven by small distinct validation sizes, managed cleanly through early monitoring of validation cross-entropy and high-percentage Dropout boundaries.
- **Grad-CAM Calibration:** Customized traditional multi-class activation mapping workflows to handle linear single-neuron binary outputs without traditional `argmax` layers.

---

## 👥 Contributors & Authors

- **Adina Saif Ullah** (Reg No: 01-135222-025) - BS IT 6B
- **Zainab Khawar** (Reg No: 01-135222-019) - BS IT 6B
- **Syeda Ammal Asim** (Reg No: 01-135222-086) - BS IT 6B

**Submitted to:** Ma'am Farwa Kazmi (2025)

---
*Disclaimer: MediScanAI is an AI-assisted diagnostic prototype built for educational and decision-support assistance. It does not replace professional clinical evaluation or the diagnostic validation of a certified radiologist.*
