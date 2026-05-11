# Decision Tree Algorithms

## Overview
This project implements **7 different Decision Tree algorithms** on the University Admission Prediction dataset. The goal is to predict whether a student will be admitted based on 6 attributes, and compare how different tree-based algorithms approach the same problem.

---

## Files
| File | Description |
|------|-------------|
| `app.py` | Plain Python script – run directly from terminal |
| `demo.ipynb` | Jupyter Notebook with explanations for each algorithm |

---

## Dataset
**Domain:** University Admission Prediction

**Attributes:** GPA, Test Score, Experience, Letters of Recommendation, SOP, Interview

**Target:** Admit (Yes / No)

| Example | GPA | Test Score | Experience | Letters | SOP | Interview | Admit |
|---------|-----|------------|------------|---------|-----|-----------|-------|
| D1 | High | High | Yes | Strong | Strong | Good | Yes |
| D2 | High | High | No | Strong | Weak | Good | Yes |
| D3 | Medium | Low | No | Weak | Weak | Poor | No |
| D4 | High | Medium | Yes | Strong | Strong | Good | Yes |
| D5 | Low | Low | No | Weak | Weak | Poor | No |
| D6 | High | High | Yes | Weak | Strong | Good | Yes |

---

## Algorithms Implemented

| # | Algorithm | Splitting Criterion | Type |
|---|-----------|-------------------|------|
| 1 | **ID3** | Information Gain | Custom (built from scratch) |
| 2 | **CART – Gini** | Gini Impurity | sklearn |
| 3 | **CART – Entropy (C4.5-like)** | Entropy | sklearn |
| 4 | **Random Forest** | Gini (100 trees, majority vote) | sklearn Ensemble |
| 5 | **Gradient Boosted Trees** | Gradient of Loss Function | sklearn Ensemble |
| 6 | **Extra Trees** | Random thresholds + Gini | sklearn Ensemble |
| 7 | **AdaBoost** | Weighted Gini (Decision Stumps) | sklearn Ensemble |

---

## Algorithm Summary

### 1. ID3 (Iterative Dichotomiser 3)
- Built from scratch without sklearn
- Selects the attribute with the highest **Information Gain** at each node
- Uses Entropy to measure impurity: `Entropy = -Σ p * log2(p)`
- Can produce multi-way splits (one branch per attribute value)

### 2. CART – Gini Impurity
- Builds binary trees using **Gini Impurity**: `Gini = 1 - Σ p²`
- Lower Gini = purer node
- Always produces binary (two-way) splits

### 3. CART – Entropy (C4.5-like)
- Same as CART but uses **Entropy** as the splitting criterion
- Approximates C4.5 behaviour which uses Gain Ratio
- Produces binary splits like standard CART

### 4. Random Forest
- Ensemble of 100 decision trees
- Each tree is trained on a **random subset of data and features** (Bagging)
- Final prediction = **majority vote** across all trees
- Also outputs feature importances

### 5. Gradient Boosted Trees
- Builds trees **sequentially** — each tree corrects the errors of the previous one
- Uses gradient descent to minimise log-loss
- More powerful on larger, noisier datasets

### 6. Extra Trees (Extremely Randomized Trees)
- Similar to Random Forest but uses **random split thresholds** instead of optimal splits
- Faster to train and often more generalized
- Also outputs feature importances

### 7. AdaBoost (Adaptive Boosting)
- Combines 50 **Decision Stumps** (trees of depth = 1)
- Misclassified examples get higher weights in the next round
- Final prediction = **weighted majority vote** of all stumps

---

## Requirements
- Python 3.x
- NumPy
- Pandas
- Scikit-learn

Install dependencies:
```
pip install numpy pandas scikit-learn
```

---

## How to Run

**Python script:**
```
python app.py
```

**Jupyter Notebook:**
```
jupyter notebook demo.ipynb
```
Or upload `demo.ipynb` to [Google Colab](https://colab.research.google.com) and run — no installation needed.

---

## Expected Output

```
=== University Admission Dataset ===
   GPA Test Score Experience Letters    SOP Interview Admit
  High       High        Yes  Strong Strong      Good   Yes
  ...

=======================================================
  1. ID3  (Information Gain)
=======================================================
  Tree structure: {'GPA': {'Medium': 'No', 'Low': 'No', 'High': 'Yes'}}
  D1: Actual=Yes  Predicted=Yes  ✓
  D2: Actual=Yes  Predicted=Yes  ✓
  D3: Actual=No   Predicted=No   ✓
  D4: Actual=Yes  Predicted=Yes  ✓
  D5: Actual=No   Predicted=No   ✓
  D6: Actual=Yes  Predicted=Yes  ✓

  Accuracy: 100.0%
  ...

=======================================================
  ACCURACY SUMMARY
=======================================================
  Model                          Accuracy
  ----------------------------------------
  ID3 (Info Gain)                  100.0%
  CART (Gini)                      100.0%
  CART (Entropy / C4.5)            100.0%
  Random Forest                    100.0%
  Gradient Boosted Trees           100.0%
  Extra Trees                      100.0%
  AdaBoost                         100.0%
=======================================================
```

---

## Note on 100% Accuracy
All models achieve 100% accuracy because the models are **trained and tested on the same 6 examples** — there is no separate test set. This is expected behavior on a small, clean dataset and is known as overfitting to training data. On a larger real-world dataset with a proper train-test split, ensemble methods like Random Forest and Gradient Boosting would be expected to outperform simpler models like ID3.

---

## Feature Importances (from Ensemble Models)

| Feature | Random Forest | Extra Trees |
|---------|--------------|-------------|
| GPA | 0.302 | 0.229 |
| Interview | 0.284 | 0.362 |
| Letters | 0.132 | 0.110 |
| Test Score | 0.118 | 0.104 |
| SOP | 0.091 | 0.115 |
| Experience | 0.074 | 0.080 |

**GPA** and **Interview** are consistently the most important features across all ensemble models.
