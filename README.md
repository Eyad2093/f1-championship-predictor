# 🏎️ F1 Championship Predictor

> An AI/ML project that predicts Formula 1 Championship winners using historical race data and machine learning models.

---

## 📌 Project Overview

This project uses real-world Formula 1 race data to build and compare machine learning models capable of predicting which team will win the championship in a given season. It applies classical ML techniques including **Logistic Regression** and **Decision Tree** classification, with feature engineering based on historical performance trends.

---

## 🚀 Features

- 📊 **Data Preprocessing** — Cleans and transforms raw F1 race data (handling missing values, deduplication, date parsing)
- 🔧 **Feature Engineering** — Derives meaningful features such as:
  - Win rate per team per season
  - Previous year's wins (momentum)
  - Race participation count
- 🤖 **Model Training & Comparison** — Trains and evaluates multiple ML models:
  - Logistic Regression
  - Decision Tree Classifier
  - Random Forest Classifier
- 📈 **Performance Evaluation** — Compares models using accuracy scores and classification reports
- 🏆 **Championship Prediction** — Identifies the most likely championship-winning team based on season statistics

---

## 🗂️ Project Structure

```
f1-championship-predictor/
│
├── F1_Championship_Prediction.ipynb   # Main Jupyter Notebook (full pipeline)
├── compare_models_analysis.py         # Script to train and compare ML models
├── F1dataset.csv                      # Historical F1 race dataset
└── README.md                          # Project documentation
```

---

## 🧠 Models Used

| Model | Description |
|-------|-------------|
| Logistic Regression | Linear classifier, best baseline model |
| Decision Tree | Non-linear, interpretable tree-based model |
| Random Forest | Ensemble method for improved robustness |

---

## 📦 Requirements

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

---

## ▶️ How to Run

### Option 1: Jupyter Notebook (Recommended)
```bash
jupyter notebook F1_Championship_Prediction.ipynb
```

### Option 2: Python Script
```bash
python compare_models_analysis.py
```

> **Note:** Make sure `F1dataset.csv` is in the same directory when running the script.

---

## 📊 Dataset

The dataset (`F1dataset.csv`) contains historical Formula 1 race results including:
- Race year and Grand Prix name
- Winning team and driver
- Lap counts and race metadata

---

## 🏁 Results

The models are trained on data up to a cutoff year and tested on the most recent 5 seasons. The best-performing model is selected based on **accuracy** and **F1-score** on the test set.

---

## 👤 Author

**Eyad** — AI & Machine Learning enthusiast  
📁 [GitHub](https://github.com/Eyad2093)

---

## 📄 License

This project is for academic and educational purposes.
