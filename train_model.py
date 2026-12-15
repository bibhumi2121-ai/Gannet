"""
Train an RF-GEO regression model for RAP-based concrete compressive strength.

Run:
    python train_model.py

The script uses:
- target column: Actual (MPa)
- nine mix-design input variables
- median imputation for missing input values
- 80:20 hold-out split (random_state=42)
- 5-fold CV on the training partition for GEO fitness (RMSE minimization)
- a compact Golden Eagle Optimization search over Random Forest hyperparameters

IMPORTANT:
This is a reproducible implementation for the supplied workbook. Confirm that
the GEO update equations, search bounds, split, and preprocessing exactly match
the final manuscript methodology before claiming identical manuscript results.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "rap_compressive_strength.xlsx"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

FEATURES = ["Cement", "NCA", "NFA", "CRAP", "FRAP", "ZSF", "SS", "Water", "SP"]
TARGET = "Actual"
RANDOM_STATE = 42
POPULATION_SIZE = 5
ITERATIONS = 4
CV_FOLDS = 5

def decode(position):
    return {
        "n_estimators": int(np.clip(round(position[0]), 100, 300)),
        "max_depth": int(np.clip(round(position[1]), 5, 100)),
        "min_samples_split": int(np.clip(round(position[2]), 2, 15)),
        "min_samples_leaf": int(np.clip(round(position[3]), 1, 8)),
        "max_features": ["sqrt", "log2"][int(np.clip(round(position[4]), 0, 1))]
    }

def make_pipeline(params):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(
            **params, random_state=RANDOM_STATE, n_jobs=-1
        ))
    ])

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Place the supplied Excel file in the data folder."
        )

    df = pd.read_excel(DATA_PATH)
    required = FEATURES + [TARGET]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = df[required].copy()
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[TARGET])
    if (df[FEATURES].dropna() < 0).any().any():
        raise ValueError("Negative mix-proportion values detected. Check the workbook.")

    missing_by_col = df[FEATURES].isna().sum().to_dict()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Search bounds: n_estimators, max_depth, min_samples_split,
    # min_samples_leaf, and encoded max_features (0=sqrt, 1=log2).
    bounds = np.array([
        [100, 300], [5, 100], [2, 15], [1, 8], [0, 1]
    ], dtype=float)

    def fitness(position):
        params = decode(position)
        estimator = make_pipeline(params)
        scores = cross_val_score(
            estimator, X_train, y_train, cv=cv,
            scoring="neg_root_mean_squared_error", n_jobs=1
        )
        return float(-scores.mean())

    rng = np.random.default_rng(RANDOM_STATE)
    population = rng.uniform(
        bounds[:, 0], bounds[:, 1], size=(POPULATION_SIZE, len(FEATURES[:5]))
    )
    fitness_values = np.array([fitness(p) for p in population])
    best_idx = int(np.argmin(fitness_values))
    best_position = population[best_idx].copy()
    best_fitness = float(fitness_values[best_idx])

    # Golden Eagle Optimization movement: attack vector toward the current
    # best prey and a perpendicular cruise vector. Propensities follow the
    # ranges specified for this project context (Pa 0.5-2.0; Pc 1.0-0.5).
    for iteration in range(ITERATIONS):
        pa = 0.5 + (2.0 - 0.5) * iteration / max(ITERATIONS - 1, 1)
        pc = 1.0 + (0.5 - 1.0) * iteration / max(ITERATIONS - 1, 1)
        for i in range(POPULATION_SIZE):
            attack = best_position - population[i]
            random_vector = rng.normal(size=population.shape[1])
            denom = float(np.dot(attack, attack))
            if denom > 1e-12:
                cruise = random_vector - (
                    np.dot(random_vector, attack) / denom
                ) * attack
            else:
                cruise = random_vector
            candidate = population[i] + (
                rng.random() * pa * attack + rng.random() * pc * cruise
            )
            candidate = np.clip(candidate, bounds[:, 0], bounds[:, 1])
            candidate_fitness = fitness(candidate)
            if candidate_fitness < fitness_values[i]:
                population[i] = candidate
                fitness_values[i] = candidate_fitness
        current_best = int(np.argmin(fitness_values))
        if fitness_values[current_best] < best_fitness:
            best_position = population[current_best].copy()
            best_fitness = float(fitness_values[current_best])
        print(
            f"GEO iteration {iteration + 1}/{ITERATIONS}: "
            f"best 5-fold CV RMSE = {best_fitness:.4f}"
        )

    best_params = decode(best_position)

    # Evaluate once on the untouched hold-out test partition.
    evaluation_model = make_pipeline(best_params)
    evaluation_model.fit(X_train, y_train)
    y_pred = evaluation_model.predict(X_test)
    test_metrics = {
        "R2": float(r2_score(y_test, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "MAE": float(mean_absolute_error(y_test, y_pred))
    }

    # Refit final deployable pipeline on all available observations.
    final_model = make_pipeline(best_params)
    final_model.fit(X, y)
    joblib.dump(final_model, ARTIFACTS / "rf_geo_model.joblib")

    # Save hold-out predictions and an actual-vs-predicted diagnostic plot.
    pd.DataFrame({
        "Actual Compressive Strength (MPa)": y_test.to_numpy(),
        "Predicted Compressive Strength (MPa)": y_pred
    }).to_csv(ARTIFACTS / "holdout_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, y_pred)
    low = float(min(y_test.min(), y_pred.min()))
    high = float(max(y_test.max(), y_pred.max()))
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set_xlabel("Actual compressive strength (MPa)")
    ax.set_ylabel("Predicted compressive strength (MPa)")
    ax.set_title("RF-GEO: held-out test set")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "actual_vs_predicted.png", dpi=300)
    plt.close(fig)

    metadata = {
        "model_name": "RF-GEO (Random Forest optimized by Golden Eagle Optimization)",
        "target": "Actual compressive strength (MPa)",
        "features": FEATURES,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "missing_input_values": missing_by_col,
        "input_medians": {
            k: float(v) for k, v in X.median(numeric_only=True).to_dict().items()
        },
        "best_parameters": best_params,
        "best_5fold_cv_rmse_on_training_partition": best_fitness,
        "test_metrics": test_metrics,
        "split": "80:20 train/test, random_state=42",
        "cv": "5-fold shuffled KFold on training partition, random_state=42",
        "optimizer": {
            "population_size": POPULATION_SIZE,
            "iterations": ITERATIONS,
            "attack_propensity_range": [0.5, 2.0],
            "cruise_propensity_range": [1.0, 0.5],
            "objective": "Minimize 5-fold cross-validated RMSE"
        },
        "data_note": (
            "The supplied workbook contains 103 rows and 3 missing SS input values. "
            "Missing input values are imputed using the median within each fitted pipeline. "
            "Verify sample count and methodology against the final manuscript before reporting."
        )
    }
    (ARTIFACTS / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("\nTraining completed.")
    print("Best parameters:", best_params)
    print("Held-out test metrics:", test_metrics)
    print("Saved deployable model and diagnostics in:", ARTIFACTS)

if __name__ == "__main__":
    main()
