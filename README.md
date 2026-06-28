🩺 MediScanAI – AI-Based Pneumonia Detection from Chest X-Rays
📌 Overview

MediScanAI is a deep learning-powered web application that detects pneumonia from chest X-ray images. The project leverages transfer learning with VGG16 to classify X-rays as Normal or Pneumonia while providing Grad-CAM visualizations to explain the model's predictions. Built with TensorFlow, Keras, and Streamlit, the application offers an interactive interface for real-time diagnosis and AI-assisted clinical support.

✨ Features
🩻 Pneumonia detection from chest X-ray images
🤖 Transfer learning using VGG16
🔥 Grad-CAM heatmaps for explainable AI
📊 Real-time predictions through Streamlit
📄 Automatic medical-style report generation
💻 Simple and interactive web interface
🛠️ Tech Stack
Python
TensorFlow
Keras
Streamlit
OpenCV
NumPy
Matplotlib
Scikit-learn
🧠 Model
Pretrained VGG16 backbone
Fine-tuned last four convolutional layers
Binary classification (Normal / Pneumonia)
Binary Cross-Entropy Loss
Adam Optimizer
Early Stopping & Model Checkpointing
📂 Dataset

Chest X-Ray Images (Pneumonia) dataset from Kaggle.

Training Images: ~5,216
Testing Images: ~624
Classes:
Normal
Pneumonia
Image Size: 224 × 224
📈 Explainable AI

Instead of only predicting a class, MediScanAI generates Grad-CAM heatmaps that highlight the lung regions influencing the model's decision, making predictions more transparent and interpretable.

🚀 Running the Project
git clone https://github.com/yourusername/MediScanAI.git

cd MediScanAI

pip install -r requirements.txt

streamlit run app.py
