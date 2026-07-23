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