# 🗞️ Fake News Detection App

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)](https://lightgbm.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A machine learning web application designed to identify misinformation and fake news articles using Natural Language Processing (NLP) and Gradient Boosting.

---

##  Table of Contents
- [Introduction](#introduction)
- [Features](#features)
- [Dataset & Methodology](#dataset--methodology)
- [Project Structure](#project-structure)
- [Installation & Usage](#installation--usage)
- [Screenshots](#screenshots)
- [Team & Credits](#team--credits)
- [References](#references)

---

## 🚀 Introduction
In an era where digital platforms increasingly lack journalistic background checks, distinguishing between reliable news and misinformation has become a critical challenge. Fake news can severely distort public perception, polarize societies, and even impact global issues like climate change. 

This project leverages Data Science and Machine Learning to build a robust classifier that evaluates news articles based on their **title** and **content**, providing users with a probability score of whether the text is reliable or potentially fake.

## ✨ Features
- **Dual TF-IDF Vectorization**: Separately processes the article's title and body content for maximum contextual accuracy.
- **LightGBM Classifier**: Utilizes a highly optimized LightGBM model (1000 rounds) trained on a massive, stratified dataset.
- **Interactive UI**: Built with Streamlit, offering a clean, user-friendly interface to paste text and get instant predictions.
- **Visual Feedback**: Displays prediction probabilities using interactive Plotly bar charts.

---

## 📊 Dataset & Methodology

### The Dataset
We utilized the **NELA-GT-2022** dataset, one of the largest multi-labelled news datasets available, containing over **1.7 million unique articles** from 361 news sources collected throughout 2022.
- **Source Labels**: Reliability labels were sourced from *Media Bias/Fact Check (MBFC)*.
- **Target Variable**: Binary classification (`0: Reliable`, `1: Unreliable`). Articles labeled as "Mixed" were excluded to ensure clear decision boundaries.

### Pre-processing & Sampling
Due to the massive size of the original database (>7GB), we employed a **stratified sampling technique** to select a representative 10% subset (~177,830 observations). This ensured that the ratio of news sources in our subset perfectly mirrored the original dataset, minimizing sampling bias.

### Modeling Journey
Our team extensively experimented with various NLP techniques and algorithms:
1. **Vectorization**: Compared TF-IDF, CountVectorizer, and Word2Vec. **TF-IDF** (applied separately to title and content) yielded the best semantic representation.
2. **Algorithms Tested**: Naive Bayes (Multinomial, Complement, Bernoulli), Logistic Regression, Random Forest, XGBoost, and Stacking Classifiers.
3. **Final Model**: **LightGBM (1000 rounds)** was selected for its superior performance, speed, and ability to handle high-dimensional sparse TF-IDF matrices effectively.

---

## 📁 Project Structure

```text
fakenews-classification/
├── app/                  # Streamlit application and serialized models
├── notebooks/            # Jupyter notebooks (Preprocessing, EDA, Modeling)
├── data/                 # Sample data and label mappings
├── README.md
└── requirements.txt
```
---

## 🛠️ Installation & Usage

### Prerequisites
* **Python**: `3.8` or higher
* **Git**

### Step-by-Step Guide

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/AlfaKoder/fakenews-classification.git](https://github.com/AlfaKoder/fakenews-classification.git)
   cd fakenews-classification
   ```
2. **Create a virtual environment and install dependencies:**
   ```bash
   # On Linux/macOS
    python3 -m venv venv
    source venv/bin/activate

    # On Windows
    python -m venv venv
    venv\Scripts\activate

    # Install requirements
    pip install -r requirements.txt
    ```
3. **Run the Streamlit App:**
   ```bash
   cd app 
   streamlit run FakeNewsDetection_Streamlit.py
   ```
4. **Access the Web Interface:**
   The application will automatically open in your default browser at `http://localhost:8501`. Paste any news title and content to test the classifier in real-time!

---

## 📸 Screenshots

### Home Page
![Home Page](app/screenshots/home.png)

### About the project
![About the Project](app/screenshots/about.png)

### Prediction Page
![Demo](app/screenshots/Demo.png)

---

## 👥 Team & Credits

This project was developed as part of the **DataScientest Bootcamp (July 2023 cohort)**.

### Developers

* **Amer Osmanovic** – [LinkedIn](https://www.google.com/search?q=https://www.linkedin.com/in/amer-osmanovic/) | [GitHub](https://www.google.com/search?q=https://github.com/AlfaKoder)
* **Ronny Storch** – [LinkedIn](https://www.google.com/search?q=https://www.linkedin.com/in/ronny-storch/)
* **Dr. Elisa Hofmann** – [LinkedIn](https://www.google.com/search?q=https://www.linkedin.com/in/elisa-hofmann/)

### Mentor

* **Sarah Le Net**

---

## 📚 References

### 1. NELA-GT-2022 Dataset
Gruppi, M., Horne, B. D., & Adalı, S. (2023). *NELA-GT-2022: A Large Multi-Labelled News Dataset for The Study of Misinformation in News Articles*. Harvard Dataverse, V4.
[Dataset Link](https://www.google.com/search?q=https://dataverse.harvard.edu/dataset.xhtml%3FpersistentId%3Ddoi:10.7910/DVN/1FF2ZS)

### 2. Media Bias / Fact Check (MBFC)

Fact-checking and source reliability ratings.
[MBFC Website](https://mediabiasfactcheck.com/)

### 3. Climate Misinformation Context
Stockholm Resilience Centre.
[Resource Link](https://www.stockholmresilience.org/)

---

## ⚠️ Disclaimer

This application is strictly for educational and demonstration purposes. While it leverages trained Machine Learning algorithms to identify patterns in text, no model is 100% accurate. Users should always exercise critical thinking and verify information across multiple trusted sources.

