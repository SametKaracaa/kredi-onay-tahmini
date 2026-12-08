"""Kredi onay modelini eğitir, değerlendirir ve kaydeder.

Kullanım:
    python train_model.py

Çıktılar:
    model/loan_model.joblib  -> eğitilmiş scikit-learn Pipeline
    model/metrics.json       -> model karşılaştırması ve test sonuçları
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import CATEGORICAL, ENGINEERED, NUMERIC, RAW_FEATURES, TARGET, add_features

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "loan_train.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "loan_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

RANDOM_STATE = 42


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path, dtype={"Dependents": "object"})
    X = df[RAW_FEATURES]
    y = (df[TARGET] == "Y").astype(int)  # 1 = onaylandı, 0 = reddedildi
    return X, y


def make_pipeline(classifier) -> Pipeline:
    """Ön işleme + sınıflandırıcıdan oluşan tek parça Pipeline."""
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    preprocess = ColumnTransformer(
        [
            ("cat", categorical, CATEGORICAL),
            ("num", numeric, NUMERIC + ENGINEERED),
        ]
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("preprocess", preprocess),
            ("model", classifier),
        ]
    )


def candidate_models() -> dict:
    return {
        "Lojistik Regresyon": LogisticRegression(max_iter=1000, C=0.5),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=2, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }


def train(data_path: Path = DATA_PATH, verbose: bool = True) -> tuple[Pipeline, dict]:
    X, y = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # 1) Aday modelleri eğitim kümesi üzerinde 5 katlı çapraz doğrulama ile karşılaştır
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison = {}
    for name, clf in candidate_models().items():
        scores = cross_validate(
            make_pipeline(clf), X_train, y_train, cv=cv, scoring=["accuracy", "roc_auc", "f1"]
        )
        comparison[name] = {
            "cv_accuracy": float(np.mean(scores["test_accuracy"])),
            "cv_roc_auc": float(np.mean(scores["test_roc_auc"])),
            "cv_f1": float(np.mean(scores["test_f1"])),
        }
        if verbose:
            print(
                f"{name:<20} CV doğruluk={comparison[name]['cv_accuracy']:.3f} "
                f"ROC-AUC={comparison[name]['cv_roc_auc']:.3f} F1={comparison[name]['cv_f1']:.3f}"
            )

    # 2) ROC-AUC'ye göre en iyi modeli seç
    best_name = max(comparison, key=lambda n: comparison[n]["cv_roc_auc"])
    best = make_pipeline(candidate_models()[best_name]).fit(X_train, y_train)

    # 3) Ayrılmış test kümesinde (%20) değerlendir
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    test = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "f1": float(f1_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),  # [[TN, FP], [FN, TP]]
        "baseline_accuracy": float(max(y_test.mean(), 1 - y_test.mean())),
        "n_test": int(len(y_test)),
    }
    if verbose:
        print(f"\nSeçilen model: {best_name}")
        print(
            f"Test doğruluk={test['accuracy']:.3f}  ROC-AUC={test['roc_auc']:.3f}  "
            f"F1={test['f1']:.3f}  (her zaman 'onay' diyen model: {test['baseline_accuracy']:.3f})"
        )
        print(f"Karışıklık matrisi [[TN, FP], [FN, TP]]: {test['confusion_matrix']}")

    # 4) Yayına alınacak son modeli tüm veriyle yeniden eğit
    final = make_pipeline(candidate_models()[best_name]).fit(X, y)

    # Uygulamada "eğitim verisinin dışında" uyarısı verebilmek için sayısal aralıklar
    ranges = {
        col: {"min": float(X[col].min()), "max": float(X[col].max())} for col in NUMERIC
    }

    metrics = {
        "selected_model": best_name,
        "comparison": comparison,
        "test": test,
        "n_rows": int(len(X)),
        "approval_rate": float(y.mean()),
        "numeric_ranges": ranges,
        "sklearn_version": sklearn.__version__,
    }
    return final, metrics


def main() -> None:
    model, metrics = train()
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nModel kaydedildi: {MODEL_PATH.relative_to(BASE_DIR)}")
    print(f"Metrikler kaydedildi: {METRICS_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
