# Phishing Email Detector

Machine learning project that detects phishing emails from statistical text features, with a focus on handling severe class imbalance.

## Problem
Phishing is a major entry point for cyber attacks. The goal is to classify emails as safe or phishing using numeric features extracted from the email body.

## Dataset
Email Phishing Dataset (Kaggle): 524,846 emails, 8 numeric features (word counts, links, domains, spelling errors, urgent keywords) and a binary label.

## Tools
Python, pandas, matplotlib, scikit-learn, Google Colab

## Method
1. Exploratory analysis: found 1.3% phishing (severe imbalance).
2. Removed 319,794 duplicate rows to prevent data leakage, leaving 205,052 rows (3.0% phishing).
3. Stratified 80/20 train-test split.
4. Trained Logistic Regression and Random Forest with `class_weight="balanced"`.
5. Tuned the decision threshold of the Random Forest.

## Results (phishing class)
| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.04 | 0.92 | 0.08 |
| Random Forest (threshold 0.5) | 0.52 | 0.14 | 0.23 |
| Random Forest (threshold 0.2) | 0.29 | 0.33 | 0.31 |

Average Precision (Random Forest): 0.26, about 9x a random baseline (~0.03).

## Key Findings
- Accuracy is misleading on imbalanced data (97% accuracy with only 14% recall).
- Lowering the threshold trades precision for recall; the right choice depends on analyst capacity.
- Most important features in the Random Forest: unique words, total words, stopwords.

## Limitations
- Features are statistics only (no email text), which limits performance.
- The threshold was chosen on the test set; a separate validation set would be more rigorous.
- The original data contained many duplicate rows.

## Notebook
See [phishing_detector.ipynb](phishing_detector.ipynb) for the full analysis.

## Future Work
- Use raw email text with TF-IDF or transformer models.
- Add a validation split and cross-validation.
- Try gradient boosting (XGBoost / LightGBM).
