import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier

from catboost import CatBoostClassifier

from src.common import load_data, FEATURE_COLS, TARGET_COL


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)


def main():
    df = load_data()
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Предобработка (нужна для LR/MLP и вообще полезна)
    prep = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    results = []
    registry = []

    def save_sklearn(model_id: str, display_name: str, model, filename: str):
        pipe = Pipeline([("prep", prep), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        f1 = float(f1_score(y_test, y_pred))

        path = MODELS_DIR / filename
        joblib.dump(pipe, path)

        results.append({"model_id": model_id, "model": display_name, "f1": round(f1, 4)})
        registry.append(
            {
                "model_id": model_id,
                "display_name": display_name,
                "kind": "sklearn_joblib",
                "path": f"models/{filename}",
                "f1": f1,
            }
        )

    # ML1 — классическая модель (с учителем)
    save_sklearn(
        "ML1",
        "ML1 — Logistic Regression (классическая)",
        LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1),
        "ml1_logreg.joblib",
    )

    # ML2 — ансамбль (бустинг)
    save_sklearn(
        "ML2",
        "ML2 — Gradient Boosting (бустинг)",
        GradientBoostingClassifier(random_state=42),
        "ml2_gbc.joblib",
    )

    # ML3 — CatBoost
    # Для CatBoost сохраним отдельно и также сохраним препроцессор
    prep.fit(X_train)
    Xtr = prep.transform(X_train)
    Xte = prep.transform(X_test)

    ml3 = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.05,
        depth=8,
        loss_function="Logloss",
        random_seed=42,
        verbose=False,
        class_weights=[1.0, 8.0],
    )
    ml3.fit(Xtr, y_train)
    y_pred = ml3.predict(Xte)
    f1 = float(f1_score(y_test, y_pred))

    joblib.dump(prep, MODELS_DIR / "preprocess.joblib")
    ml3.save_model(str(MODELS_DIR / "ml3_catboost.cbm"))

    results.append({"model_id": "ML3", "model": "ML3 — CatBoost", "f1": round(f1, 4)})
    registry.append(
        {
            "model_id": "ML3",
            "display_name": "ML3 — CatBoost (продвинутый бустинг)",
            "kind": "catboost",
            "path": "models/ml3_catboost.cbm",
            "preprocess_path": "models/preprocess.joblib",
            "f1": f1,
        }
    )

    # ML4 — ансамбль (бэггинг)
    save_sklearn(
        "ML4",
        "ML4 — Random Forest (бэггинг)",
        RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
        ),
        "ml4_rf.joblib",
    )

    # ML5 — стэкинг
    stack = StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1)),
            ("rf", RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1, class_weight="balanced_subsample")),
            ("gb", GradientBoostingClassifier(random_state=42)),
        ],
        final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1),
        n_jobs=-1,
    )
    save_sklearn(
        "ML5",
        "ML5 — Stacking (стэкинг)",
        stack,
        "ml5_stack.joblib",
    )

    # ML6 — полносвязная нейросеть (MLPClassifier)
    save_sklearn(
        "ML6",
        "ML6 — MLPClassifier (глубокая НС)",
        MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            max_iter=400,
            random_state=42,
            early_stopping=True,
            n_iter_no_change=20,
        ),
        "ml6_mlp.joblib",
    )

    # Сохраняем метрики и реестр
    metrics_df = pd.DataFrame(results).sort_values("f1", ascending=False)
    metrics_df.to_csv(REPORTS_DIR / "metrics.csv", index=False)

    (MODELS_DIR / "registry.json").write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("OK: модели обучены и сохранены")
    print(metrics_df)


if __name__ == "__main__":
    main()