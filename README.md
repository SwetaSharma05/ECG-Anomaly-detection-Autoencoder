# ECG-Anomaly-detection-Autoencoder

# 📌 Project Overview

This project implements an ECG Anomaly Detection System using a Deep Learning Autoencoder built with TensorFlow and Keras.

The main objective is to identify abnormal Electrocardiogram (ECG) signals by learning the reconstruction patterns of normal ECG recordings.

The model is trained exclusively on normal ECG samples. During testing, it calculates the reconstruction error for each ECG signal. Signals with reconstruction errors exceeding a predefined threshold are classified as anomalies.

This approach uses unsupervised learning for anomaly detection.

# 🎯 Objectives

- Analyze ECG signals to identify normal and abnormal patterns.
- Build a deep learning-based autoencoder model.
- Train the model using only normal ECG samples.
- Detect anomalies using reconstruction error.
- Evaluate model performance using classification metrics and a confusion matrix.

# 🧠 Model Architecture

The project uses a fully connected (Dense) Autoencoder consisting of an Encoder, Bottleneck, and Decoder.

Architecture:
Input Layer (140 Features)
        |
        v
   Dense Layer (64)
        |
        v
   Dense Layer (32)
        |
        v
   Dense Layer (16)
        |
        v
  Bottleneck (8)
        |
        v
   Dense Layer (16)
        |
        v
   Dense Layer (32)
        |
        v
   Dense Layer (64)
        |
        v
  Output Layer (140)

**Model Configuration:**

| Parameter               | Value |
|-------------------------|--------|
| Input Features          | 140 |
| Bottleneck Dimension    | 8 |
| Optimizer               | Adam |
| Learning Rate           | 0.001 |
| Loss Function           | Mean Squared Error (MSE) |
| Batch Size              | 512 |
| Maximum Epochs          | 20 |
| Early Stopping Patience | 5 |
| Total Parameters        | 23,668 |

# ⚙️ Methodology

# 1. Data Loading
- Load the ECG dataset using Pandas.
- Remove missing values.
- Separate ECG features and corresponding labels.
- Convert the labels into binary classes:
  - `0` – Normal
  - `1` – Anomaly

# 2. Data Splitting
- Split the dataset into training and testing sets.
- Training percentage: 80%
- Testing percentage: 20%
- Use stratified sampling to maintain class distribution.

# 3. Data Preprocessing
- Apply MinMaxScaler to normalize the ECG features.
- Fit the scaler only on normal training samples.
- Transform both training and testing data using the fitted scaler.

# 4. Autoencoder Training
- Train the autoencoder using only normal ECG samples.
- Use Mean Squared Error (MSE) as the reconstruction loss.
- Apply Early Stopping to prevent unnecessary training and restore the best model weights.

# 5. Anomaly Detection
Calculate the reconstruction error between the original ECG signal and its reconstructed output.

The anomaly threshold is calculated as:

threshold = train_errors.mean() + train_errors.std()


Classification:

if reconstruction_error > threshold:
    prediction = "Anomaly"
else:
    prediction = "Normal"


# 6. Model Evaluation
Evaluate the model using:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Visualize the reconstruction error distribution for normal and anomalous ECG signals.

# 📊 Dataset Information

The project uses an ECG dataset stored in `ecg.csv`.

Dataset information from the notebook:

| Description | Value |
|-------------|------:|
| Total Samples | 4,998 |
| ECG Features | 140 |
| Total Columns | 141 |
| Training Samples (Normal Only) | 1,663 |
| Testing Samples | 1,000 |

The final column represents the class label, while the remaining 140 columns contain ECG signal features.

Note: The dataset file `ecg.csv` must be placed in the project directory before running the notebook.

# 📈 Results

The trained autoencoder achieved the following performance on the test dataset:

| Metric | Normal | Anomaly |
|--------|-------:|--------:|
| Precision | 0.85 | 0.91 |
| Recall | 0.88 | 0.89 |
| F1-Score | 0.86 | 0.90 |

**Overall Accuracy: 88.5%**

Additional results:
- Macro Average F1-Score: 0.88
- Weighted Average F1-Score: 0.89
- Reconstruction Error Threshold: 0.016264051

The model demonstrates the ability to distinguish normal and anomalous ECG signals using reconstruction error.

## 📉 Visualizations

The notebook includes the following visualizations:

1. ECG Class Distribution
2. Autoencoder Training and Validation Loss
3. Normal vs Anomalous Reconstruction Error Distribution
4. Confusion Matrix

These visualizations help understand model training, anomaly separation, and classification performance.

# 🛠️ Technologies Used

- **Python** – Programming Language
- **NumPy** – Numerical Computing
- **Pandas** – Data Processing
- **Matplotlib** – Data Visualization
- **Seaborn** – Statistical Visualization
- **Scikit-learn** – Data Preprocessing and Model Evaluation
- **TensorFlow** – Deep Learning Framework
- **Keras** – Autoencoder Model Development
- **Jupyter Notebook** – Development Environment


⭐ If you find this project interesting, consider giving it a star!
