# Concrete Strength Prediction System

Predicts concrete compressive strength (MPa) from mix proportions and age.
Dataset: UCI Concrete Compressive Strength (1,030 rows; 1,005 after de-duplication).

## Run
    pip install -r requirements.txt
    python train.py        # trains 3 models, saves model.joblib + metrics.json
    streamlit run app.py

## Pipeline
1. Preprocessing: clean column names, drop duplicates, 80/20 split
2. Feature engineering/selection: water/binder ratio, log(age)
3. Models: Linear Regression, Random Forest, Gradient Boosting (grid-searched, 5-fold CV)
4. Evaluation: R², MAE, RMSE on hold-out set (best: Gradient Boosting, R² ≈ 0.94)
