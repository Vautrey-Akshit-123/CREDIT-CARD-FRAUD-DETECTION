# Credit Card Fraud Detection using Hybrid Machine Learning Models

A dissertation project comparing single-algorithm and hybrid machine learning models for detecting credit card fraud on the ULB Credit Card Fraud Detection dataset, with a live Streamlit demo app for real-time predictions and SHAP-based explainability.

## Overview

Financial fraud costs organizations billions of dollars annually, and traditional rule-based detection systems struggle with high false-positive rates and poor adaptability to evolving fraud tactics. This project evaluates whether **hybrid machine learning models** can outperform single-algorithm approaches for fraud detection under realistic conditions — extreme class imbalance, anonymized features, and low-latency operational requirements.

Seven models were trained and evaluated on the same preprocessing pipeline:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- Artificial Neural Network (ANN)
- Soft Voting Hybrid Ensemble (Random Forest + XGBoost + LightGBM)
- Stacked Classifier (XGBoost + Random Forest, meta-learner: Logistic Regression)

## Dataset

- **Source:** [ULB Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Kaggle)
- **Size:** 284,807 transactions, 31 features
- **Fraud cases:** 492 (0.172%) — extreme class imbalance
- **Features:** `Time`, `Amount` (raw), `V1`–`V28` (PCA-anonymized)

> The raw `creditcard.csv` file is **not included** in this repository due to its size and data-handling policy. Download it directly from Kaggle and place it in the project root before running the notebook.

## Methodology

1. **Preprocessing:** No missing values/duplicates. `Time` excluded from modeling. `Amount` and `Time` scaled with `StandardScaler`.
2. **Train/Test Split:** Stratified 70/30 split (`random_state=42`) to preserve real-world fraud prevalence in the test set.
3. **Class Imbalance:** SMOTE oversampling applied **only to the training set** (`sampling_strategy=0.2`), avoiding data leakage into evaluation.
4. **Model Training:** All models trained on the SMOTE-balanced training set; tree-based models used unscaled features, others used scaled features.
5. **Evaluation Metrics:** Recall, F1-Score, Precision, and AUC-ROC — prioritized over raw accuracy due to severe class imbalance.
6. **Interpretability:** SHAP (TreeExplainer) applied to the best-performing model to identify key predictive features.

## Results

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|---|
| **LightGBM** | 0.99949 | 0.88235 | 0.81081 | **0.84507** | 0.96892 |
| XGBoost | 0.99946 | 0.86957 | 0.81081 | 0.83916 | 0.97658 |
| Hybrid (RF + XGB + LGBM) | 0.99945 | 0.86331 | 0.81081 | 0.83624 | 0.97252 |
| Random Forest | 0.99934 | 0.81507 | 0.80405 | 0.80952 | 0.96577 |
| Neural Network (ANN) | 0.99936 | 0.84444 | 0.77027 | 0.80565 | 0.95998 |
| Logistic Regression | 0.99435 | 0.21368 | 0.84459 | 0.34106 | 0.96383 |

**Key findings:**
- **LightGBM** achieved the best overall F1-Score (0.845) and detected ~81% of frauds at high precision (0.882).
- The **hybrid ensemble** performed comparably (F1-Score 0.836), confirming the robustness of combining multiple learners.
- SHAP analysis identified **V4, V14, and V12** as the most influential features driving fraud predictions.
- Gradient boosting and hybrid ensembles substantially outperform Logistic Regression on this imbalanced task.

## Interactive Demo

A Streamlit web application (`app.py`) demonstrates real-time fraud prediction using the trained LightGBM model:

- Interactive sliders/inputs for `Time`, `Amount`, and `V1`–`V28`
- Real-time fraud probability with color-coded risk levels
- On-demand SHAP waterfall plot explaining individual predictions

### Running the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
├── creditcard.csv              # Dataset (not included — download from Kaggle)
├── finance_fraud_detection.ipynb   # Main notebook: EDA, preprocessing, training, evaluation, SHAP
├── app.py                      # Streamlit real-time fraud detection interface
├── model_LightGBM.pkl          # Trained LightGBM model (used by app.py)
├── scaler.pkl                  # Fitted StandardScaler (used by app.py)
├── results/                    # Saved plots, tables, and evaluation outputs
└── README.md
```

## Tech Stack

- **Language:** Python 3.12+
- **Data handling:** pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Modeling:** scikit-learn, XGBoost, LightGBM, TensorFlow/Keras, imbalanced-learn (SMOTE)
- **Interpretability:** SHAP
- **Deployment:** Streamlit

## Limitations

- Dataset collected in 2013 — does not capture modern fraud patterns (mobile payments, synthetic identities, AI-generated attacks).
- SMOTE-generated synthetic samples may not perfectly reflect real fraudulent behavior.
- Binary classification only — no fraud-type classification or severity scoring.
- No real-time streaming or latency testing; offline evaluation only.
- No adversarial robustness testing.
- Limited hyperparameter tuning due to computational constraints (i5 CPU, 8GB RAM).

## Future Work

- Multi-class fraud-type classification (card-not-present, account takeover, money mule, etc.)
- Real-time/streaming detection with concept-drift handling
- Advanced hybrid architectures (e.g., CNN-LSTM ensembles, autoencoder + tree hybrids)
- Adversarial robustness testing
- Evaluation on newer datasets (e.g., IEEE-CIS Fraud Detection)


## Author

- NAME : **AKSHIT VAUTREY**
- Email: vautreyakshit@gmail.com

## License

This project uses the [ULB Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), which is publicly available for academic and non-commercial use. Please refer to the dataset's license on Kaggle before any commercial use.
