# 🌍 AI-Driven Corporate Greenwashing Detection Framework

## 📌 Project Overview

This project develops an AI-powered NLP framework to detect corporate greenwashing using the **DistilBERT** transformer model. It analyzes corporate sustainability reports and classifies environmental claims as **Genuine** or **Greenwashing**.

## ❓ Problem Statement

Many companies exaggerate or misrepresent their environmental efforts (greenwashing). Detecting such misleading claims manually is time-consuming and subjective. This project automates the detection process using NLP and Deep Learning.

## 🎯 Objectives

* Build a binary classification model using DistilBERT
* Detect misleading sustainability claims
* Develop a Streamlit dashboard for deployment
* Provide insights for decision-makers

## 📊 Dataset

**Dataset:** Climate Fever / Corporate Sustainability Dataset

**Preprocessing:**

* Tokenization
* Stopword removal
* Padding & truncation
* Train-test split

## 🧠 Model

* **Model:** DistilBERT
* **Framework:** Hugging Face Transformers
* **Optimizer:** AdamW
* **Loss Function:** Binary Cross Entropy

**Evaluation Metrics:**

* Accuracy
* Precision
* Recall
* F1-score

## ⚙️ Installation

```bash
git clone https://github.com/your-username/greenwashing-detection.git
cd greenwashing-detection
pip install -r requirements.txt
```

## 🚀 Run the Application

```bash
streamlit run app.py
```

## 📄 License

This project is intended for educational and research purposes.
