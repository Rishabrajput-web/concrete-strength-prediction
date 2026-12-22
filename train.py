"""Train and compare models for concrete compressive strength prediction."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split

RENAME = {
    "Cement (kg in a m^3 mixture)": "cement",
    "Blast Furnace Slag (kg in a m^3 mixture)": "slag",
    "Fly Ash (kg in a m^3 mixture)": "fly_ash",
    "Water (kg in a m^3 mixture)": "water",
    "Superplasticizer (kg in a m^3 mixture)": "superplasticizer",
    "Coarse Aggregate (kg in a m^3 mixture)": "coarse_agg",
    "Fine Aggregate (kg in a m^3 mixture)": "fine_agg",
    "Age (day)": "age",
}
TARGET = "strength"


DATA_URL = ("https://raw.githubusercontent.com/ybifoundation/Dataset/main/"
            "Concrete%20Compressive%20Strength.csv")


def _find_csv():
    """Look for the dataset next to this file; fall back to downloading it."""
    here = Path(__file__).resolve().parent
    for p in (here / "data" / "concrete.csv", here / "concrete.csv"):
        if p.exists():
            return str(p)
    return DATA_URL


def load_data(path=None):
    df = pd.read_csv(path or _find_csv())
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=RENAME)
    df = df.rename(columns={df.columns[-1]: TARGET})
    return df.drop_duplicates().reset_index(drop=True)


def add_features(df):
    """Engineered features (feature selection / domain knowledge)."""
    X = df.copy()
    binder = X["cement"] + X["slag"] + X["fly_ash"]
    X["water_binder_ratio"] = X["water"] / binder.replace(0, np.nan)
    X["log_age"] = np.log1p(X["age"])
    return X


def main():
    df = load_data()
    print(f"Rows after de-duplication: {len(df)}")
    X = add_features(df.drop(columns=TARGET))
    y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    cv = KFold(5, shuffle=True, random_state=42)
    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        "Gradient Boosting": GridSearchCV(
            GradientBoostingRegressor(random_state=42),
            {"n_estimators": [300, 600], "learning_rate": [0.05, 0.1],
             "max_depth": [3, 4], "subsample": [0.8, 1.0]},
            cv=cv, scoring="r2", n_jobs=-1,
        ),
    }

    results, fitted = {}, {}
    for name, model in candidates.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        results[name] = {
            "r2": float(r2_score(y_te, pred)),
            "mae": float(mean_absolute_error(y_te, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
            "cv_r2": float(cross_val_score(
                getattr(model, "best_estimator_", model), X_tr, y_tr, cv=cv, scoring="r2").mean()),
        }
        fitted[name] = model
        print(f"{name:20s} R2={results[name]['r2']:.3f} MAE={results[name]['mae']:.2f} "
              f"RMSE={results[name]['rmse']:.2f} CV-R2={results[name]['cv_r2']:.3f}")

    best_name = max(results, key=lambda k: results[k]["r2"])
    best = getattr(fitted[best_name], "best_estimator_", fitted[best_name])
    imp = dict(zip(X.columns, best.feature_importances_.tolist())) if hasattr(best, "feature_importances_") else {}

    joblib.dump({"model": best, "features": list(X.columns)}, "model.joblib")
    json.dump({"best_model": best_name, "results": results, "importances": imp},
              open("metrics.json", "w"), indent=2)
    print(f"\nBest model: {best_name} -> saved model.joblib")


if __name__ == "__main__":
    main()
