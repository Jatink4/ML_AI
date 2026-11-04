# 🧠 Machine Learning & Deep Learning Portfolio

Welcome to the **ML & Deep Learning Projects** repository. This repository showcases end-to-end implementations of foundational and modern Machine Learning, Deep Learning, and Natural Language Processing algorithms.

Each project demonstrates complete machine learning workflows: exploratory data analysis (EDA), data cleaning & feature preprocessing, model architecture design, training, optimization, evaluation, and comparative performance analysis.

---

## 📂 Repository Structure

```text
ML_AI/
│
├── ANN/                                # Artificial Neural Networks
│   ├── Learning/
│   │   └── Basic.ipynb                 # Fundamentals of forward/backward propagation & optimizers
│   └── Project/
│       ├── Iris.csv                    # Iris dataset (150 samples, 4 features, 3 classes)
│       └── finalproject.ipynb          # End-to-end Iris classification: Perceptron vs Deep ANN
│
├── CNN/                                # Convolutional Neural Networks
│   └── Project/
│       ├── generate_mnist.py           # Script to auto-generate MNIST CSVs (prevents >100MB GitHub limit)
│       └── final.ipynb                 # Benchmark study: Perceptron vs ANN vs CNN on image data
│
├── NLP/                                # Natural Language Processing
│   └── Project/
│       ├── train.txt                   # Emotion-labeled text dataset (16,000 records)
│       └── finalproject.ipynb          # Text emotion classification: BoW vs TF-IDF with Naive Bayes & Logistic Regression
│
├── RNN/                                # Recurrent Neural Networks (In progress)
│   ├── Learning/
│   └── Project/
│
├── .vscode/
│   └── settings.json                   # Automated VS Code Python interpreter configuration
├── .gitignore                          # Ignores virtual environments & data caches
└── README.MD                           # Repository documentation & learning outcomes
```

---

## 🚀 Projects Overview

| # | Domain | Project | Models Implemented | Best Metric |
|---|---|---|---|---|
| **1** | **ANN** | [Iris Flower Species Classification](#1-artificial-neural-networks-ann--iris-species-classification) | Perceptron, Multi-Layer Deep ANN | **96.7% Accuracy** |
| **2** | **CNN** | [MNIST Digit Recognition & Architecture Benchmark](#2-convolutional-neural-networks-cnn--mnist-digit-recognition) | Perceptron, Deep ANN, Conv2D CNN | **98.8% Accuracy** |
| **3** | **NLP** | [Text Emotion Classification](#3-natural-language-processing-nlp--text-emotion-classification) | Multinomial Naive Bayes, Logistic Regression | **86.3% Accuracy** |

---

## 1. Artificial Neural Networks (ANN) — Iris Species Classification

📁 **Location:** [`ANN/Project/finalproject.ipynb`](ANN/Project/finalproject.ipynb)  
📊 **Dataset:** Iris Flower Dataset (150 samples, 4 continuous features: sepal/petal length & width; 3 target classes: *Setosa*, *Versicolor*, *Virginica*)

### What Was Done:
1. **Exploratory Data Analysis (EDA):**
   - Examined class balance (50 samples per species).
   - Generated feature interaction distributions via Seaborn pairplots (`sns.pairplot`).
2. **Feature Engineering & Preprocessing:**
   - Label encoding with `LabelEncoder` for target species classes.
   - Feature scaling with `StandardScaler` ($\mu=0, \sigma=1$) to prevent gradient variance issues across different measurement scales.
   - One-hot encoding targets with `to_categorical` for multi-class crossentropy loss.
3. **Model Development:**
   - **Baseline:** Single-layer linear `Perceptron` classifier from Scikit-Learn.
   - **Deep ANN:** Built using Keras `Sequential`:
     - Layer 1: Dense (16 neurons, `ReLU` activation, input shape = 4)
     - Layer 2: Dense (8 neurons, `ReLU` activation)
     - Output Layer: Dense (3 neurons, `Softmax` activation)
   - Compiled with the `Adam` optimizer and `categorical_crossentropy` loss.
   - Trained over 100 epochs with a validation split of 20%.

### Results:
| Model Architecture | Accuracy | Key Observations |
|---|---|---|
| **Perceptron (Baseline)** | 90.0% | Struggles on non-linearly separable boundary between *Versicolor* and *Virginica*. |
| **Deep Multi-Layer ANN** | **96.7%** | Non-linear ReLU activations accurately capture complex multi-dimensional decision boundaries. |

### Key Learning Outcomes:
- **Linear vs. Non-linear Classifiers:** Understood why single-layer perceptrons fail on non-linearly separable problems and how hidden layers with non-linear activation functions (`ReLU`) solve this limitation.
- **Importance of Scaling:** Verified that neural networks converge significantly faster and more reliably when continuous inputs are standard-scaled.
- **Multi-Class Probabilities:** Mastered the use of `Softmax` activation in the final layer combined with `Categorical Crossentropy` to produce calibrated class probability distributions.

---

## 2. Convolutional Neural Networks (CNN) — MNIST Digit Recognition

📁 **Location:** [`CNN/Project/final.ipynb`](CNN/Project/final.ipynb)  
📊 **Dataset:** MNIST Handwritten Digits (60,000 training images, 10,000 test images, $28 \times 28$ grayscale pixels, 10 digit classes)

### What Was Done:
1. **Data Pipeline & Formatting:**
   - Extracted 784 pixel intensity values ($[0, 255]$) from CSV format.
   - Normalized pixel values to $[0.0, 1.0]$ float representation.
   - Reshaped vectors into 2D matrices ($28 \times 28$) for dense networks and 3D tensors ($28 \times 28 \times 1$) with channel dimension for convolutional layers.
   - One-hot encoded digit targets (0–9) using `to_categorical`.
2. **Architectural Comparison Study:**
   Implemented, trained, and benchmarked three distinct architectures under identical conditions (5 epochs, batch size 32, validated against 10,000 test images):
   - **Model 1: Perceptron** (`Flatten` $\rightarrow$ `Dense(10, Softmax)` with `SGD`).
   - **Model 2: Deep ANN** (`Flatten` $\rightarrow$ `Dense(128, ReLU)` $\rightarrow$ `Dense(64, ReLU)` $\rightarrow$ `Dense(10, Softmax)` with `Adam`).
   - **Model 3: Deep CNN** (`Conv2D(32, 3x3)` $\rightarrow$ `MaxPooling2D(2x2)` $\rightarrow$ `Conv2D(64, 3x3)` $\rightarrow$ `MaxPooling2D(2x2)` $\rightarrow$ `Flatten` $\rightarrow$ `Dense(64, ReLU)` $\rightarrow$ `Dense(10, Softmax)` with `Adam`).
3. **Evaluation & Visualization:**
   - Plotted side-by-side training vs. validation accuracy curves for each architecture.
   - Evaluated sample image predictions side-by-side to visualize correct and incorrect classifications.
   - Computed and plotted a comprehensive **Confusion Matrix Heatmap** to identify common misclassifications (e.g., distinguishing 4 vs. 9 or 3 vs. 5).
   - Plotted final comparative performance bar charts across all three models.

### Results:
| Architecture | Test Accuracy | Parameters / Characteristics |
|---|---|---|
| **Perceptron** | 88.1% | Linear classifier; no hidden representations or feature extraction. |
| **Deep ANN (MLP)** | 96.0% | Learns pixel interactions, but completely loses 2D spatial locality. |
| **Deep CNN** | **98.8%** | Preserves spatial relationships; extracts hierarchical edge and shape features. |

### Key Learning Outcomes:
- **Spatial Invariance & Receptive Fields:** Understood why flattening an image destroys 2D spatial correlation, and how 2D convolutional kernels (`Conv2D`) preserve topological pixel locality.
- **Downsampling with Pooling:** Learned how `MaxPooling2D` reduces spatial dimensionality, shrinks parameter counts, and provides translation invariance.
- **Hierarchical Feature Learning:** Observed how early convolutional layers detect low-level edges and corners, while deeper layers compose them into complex digit loops and strokes.

---

## 3. Natural Language Processing (NLP) — Text Emotion Classification

📁 **Location:** [`NLP/Project/finalproject.ipynb`](NLP/Project/finalproject.ipynb)  
📊 **Dataset:** Emotion in Text Dataset (16,000 records categorized into 6 emotional states: *joy, sadness, anger, fear, love, surprise*)

### What Was Done:
1. **End-to-End NLP Preprocessing Pipeline:**
   - Case normalization (converting all text to lowercase).
   - Punctuation stripping using Python's `str.maketrans`.
   - Numeric character removal (eliminating raw digits).
   - Emoji and non-ASCII character filtering.
   - Stopword removal leveraging NLTK's English stopword corpus.
2. **Text Vectorization (Feature Extraction):**
   - **Bag-of-Words (BoW):** Implemented via `CountVectorizer` to measure raw n-gram term frequencies.
   - **TF-IDF:** Implemented via `TfidfVectorizer` to penalize universally frequent words and emphasize discriminative terms.
3. **Machine Learning Classifiers:**
   - Trained a **Multinomial Naive Bayes** model on Bag-of-Words features.
   - Trained a **Multinomial Naive Bayes** model on TF-IDF features.
   - Trained an optimized **Logistic Regression** classifier (`max_iter=1000`) on TF-IDF features.
4. **Evaluation:**
   - Evaluated performance across an 80/20 train/test stratified split using accuracy metrics.

### Results:
| Feature Representation | Classifier | Test Accuracy |
|---|---|---|
| **Bag of Words (CountVectorizer)** | Multinomial Naive Bayes | 76.81% |
| **TF-IDF (TfidfVectorizer)** | Multinomial Naive Bayes | 66.09% |
| **TF-IDF (TfidfVectorizer)** | **Logistic Regression** | **86.28%** |

### Key Learning Outcomes:
- **Importance of Text Preprocessing:** Realized that noise removal (punctuation, numbers, stopwords) drastically reduces vocabulary dimensionality without losing semantic emotional intent.
- **Bag of Words vs. TF-IDF:** Understood the mathematical mechanics of Term Frequency-Inverse Document Frequency ($TF \times IDF$) and how document frequency weighting dampens common non-informative words.
- **Generative vs. Discriminative Classifiers:** Learned why Naive Bayes (a generative probabilistic model assuming conditional independence) can struggle with weighted continuous TF-IDF scores, whereas Logistic Regression (a discriminative linear classifier) leverages continuous TF-IDF features to achieve superior classification accuracy (**86.3%**).

---

## 🛠️ Environment Setup & Running Locally

This repository includes a pre-configured Python 3.11 virtual environment setup compatible with TensorFlow, Scikit-Learn, and PyData tools.

### 1. Prerequisites
- Python 3.11 installed (recommended for TensorFlow 2.x stability on Windows).

### 2. Virtual Environment Setup
```powershell
# Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd ML_AI

# Create virtual environment with Python 3.11
python -m venv .venv

# Activate the virtual environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install required dependencies
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn nltk ipykernel
```

### 3. Register Jupyter Kernel
```powershell
python -m ipykernel install --user --name "ml_ai_env" --display-name "Python 3.11 (ML_AI .venv)"
```

### 4. Running in VS Code
1. Open the project folder in **Visual Studio Code**.
2. Open any `.ipynb` file.
3. Click **"Select Kernel"** at the top right of the notebook editor.
4. Select **`Python 3.11 (ML_AI .venv)`**.
5. Run individual cells with <kbd>Shift</kbd> + <kbd>Enter</kbd> or click **Run All**.

---

## 📦 Key Technologies & Libraries

- **Deep Learning Framework:** TensorFlow 2.21, Keras 3
- **Machine Learning Utilities:** Scikit-Learn (Perceptron, Naive Bayes, Logistic Regression, StandardScaler, Metrics)
- **Natural Language Processing:** NLTK, CountVectorizer, TfidfVectorizer
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
