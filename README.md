# 🏎️ F1 Championship Predictor

> An AI/ML project that predicts Formula 1 Championship winners using 70+ years of historical race data — built to help investors and sponsors make smarter, data-driven decisions.

---

## 📌 Business Problem & Purpose

**Who is this for?**
- 💰 **Investors** looking to back the right F1 team
- 🏷️ **Sponsors** choosing which teams or drivers to associate their brand with
- 📊 **Analysts & Teams** benchmarking performance and competitive positioning

**What problem does it solve?**

The Formula 1 industry involves billions of dollars in sponsorship and investment decisions every year. Yet most of these decisions are made based on gut feeling, reputation, or limited data. This project applies **machine learning classification** to decades of real race data to objectively predict which team or driver will win the championship — providing an evidence-based foundation for financial and strategic decisions.

---

## 🎯 Project Objectives

1. **Predict Championship Winners** — Identify which F1 team has the highest probability of winning the championship in a given season
2. **Driver Performance Analysis** — Rank drivers by recent form and team association to identify top sponsorship targets
3. **Feature Importance Discovery** — Determine which factors (win rate, momentum, historical wins) most strongly predict championship success
4. **Investment Recommendations** — Provide actionable, data-backed guidance for investors and sponsors
5. **Model Comparison** — Train and compare multiple ML algorithms to find the most reliable predictor

---

## 🧠 ML Problem Type

This is a **Binary Classification Problem**:
- `is_champion = 1` → Team won the championship that year
- `is_champion = 0` → Team did not win the championship

---

## 🔬 Methodology (4-Phase Approach)

### Phase 1 — Problem & Data Understanding
- Loaded and explored 70+ years of F1 race data
- Key columns: `date`, `grand_prix`, `winner_name`, `team`, `year`, `laps`
- Identified class imbalance (few champions vs many non-champions per year)

### Phase 2 — Data Preparation
- Converted dates to proper datetime format
- Filled missing lap counts using median imputation
- Removed duplicate race records
- Conducted EDA: dominant teams (Ferrari, McLaren, Mercedes), geographic race distribution, growth of the race calendar

### Phase 3 — Feature Engineering
| Feature | Description |
|--------|-------------|
| `wins` | Total race victories in a season |
| `win_rate` | Wins per race (efficiency metric) |
| `prev_year_wins` | Previous season's victories (historical strength) |
| `momentum` | Whether team is improving or declining year-over-year |
| `is_champion` | Target variable — did the team win that year's championship? |

> Time-based data splitting was used (not random) to simulate real prediction scenarios and prevent data leakage from future seasons.

### Phase 4 — Modeling & Evaluation
Three classification models were trained and compared:

| Model | Description |
|-------|-------------|
| **Logistic Regression** | Linear classifier — interpretable and strong baseline |
| **Decision Tree** | Non-linear, transparent, easy to explain to stakeholders |
| **Random Forest** | Ensemble method — robust to noise and non-linear patterns |

Models were evaluated using:
- **Accuracy** — percentage of correct predictions
- **Precision** — of teams predicted as champions, how many actually were
- **Recall** — of actual champions, how many were correctly identified
- **F1-Score** — balanced metric combining precision and recall
- **Confusion Matrix** — visual breakdown of prediction outcomes

---

## 📊 Key Findings

- ✅ **Most Predictive Features**: `wins` (total victories) and `win_rate` (wins-per-race) are the strongest predictors of championship success
- 🏆 **Best Model**: Logistic Regression achieved **87.5% accuracy** on the test set
- 📈 **Momentum Matters**: Teams with improving trends year-over-year are significantly more likely to become champions
- 🌍 **Historical Dominance**: A small number of teams (Ferrari, Mercedes, McLaren, Red Bull) account for the vast majority of championships

---

## 💼 Business Value

| Stakeholder | Value Delivered |
|------------|-----------------|
| **Investors** | Data-driven rankings of most likely championship-winning teams to guide capital allocation |
| **Sponsors** | Evidence-based identification of top-performing drivers and teams for brand association |
| **Teams** | Performance benchmarking against historical champions for competitive self-assessment |

---

## 🗂️ Project Structure

```
f1-championship-predictor/
│
├── F1_Championship_Prediction.ipynb      # Full ML pipeline (Jupyter Notebook)
├── compare_models_analysis.py            # Script to compare all ML models
├── F1dataset.csv                         # Historical F1 race dataset (70+ years)
├── F1_Championship_Predictor.pptx        # Project presentation slides
└── README.md                             # Project documentation
```

---

## 📦 Requirements

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

---

## ▶️ How to Run

### Option 1: Jupyter Notebook (Recommended — full pipeline)
```bash
jupyter notebook F1_Championship_Prediction.ipynb
```

### Option 2: Python Script (Model comparison only)
```bash
python compare_models_analysis.py
```

> **Note:** Ensure `F1dataset.csv` is in the same directory before running.

---

## 🔮 Next Steps

1. Monitor team performance throughout the live season
2. Update predictions as new race data becomes available
3. Factor in additional variables: team budgets, technical regulations, driver transfers
4. Build a real-time prediction dashboard

---

## 👤 Author

**Eyad** — AI & Machine Learning  
📁 [GitHub](https://github.com/Eyad2093)

---

## 📄 License

This project is for academic and educational purposes.

---

*Created: December 2025 | Model: Machine Learning Classification (Logistic Regression / Decision Tree / Random Forest)*
