"""Core ML Pipeline cho bài toán dự đoán rời bỏ khách hàng (Customer Churn)
trong hệ sinh thái Vingroup.

Minh họa đầy đủ 6 bước chuẩn tránh Data Leakage:
1. Tải dữ liệu & tạo đặc trưng (Feature Engineering)
2. Chia tập Stratified Train / Test trước khi fit bất kỳ bộ biến đổi nào
3. Tiền xử lý (Imputation + is_missing indicator, Scaling, One-Hot Encoding)
4. Đánh giá chéo (Stratified K-Fold CV) so sánh Baseline vs Random Forest
5. Đánh giá cuối cùng trên tập Test (Precision, Recall, F1, ROC-AUC, PR-AUC)
6. Phân tích lỗi (Error Analysis)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "age",
    "services_used_count",
    "tenure_months",
    "monthly_spend_vnd_m",
    "xanh_sm_trips_30d",
    "support_tickets_90d",
    "satisfaction_score",
    "spend_per_service",
    "tickets_per_month",
]

CATEGORICAL_FEATURES = ["city", "primary_brand"]
TARGET_COL = "is_churn"


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Đọc dữ liệu CSV từ đường dẫn."""
    return pd.read_csv(csv_path)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Bước 4 (không phụ thuộc thống kê toàn cục nên an toàn trước/sau split):
    Tạo thêm đặc trưng nghiệp vụ theo từng dòng.
    """
    out = df.copy()
    out["spend_per_service"] = out["monthly_spend_vnd_m"] / out["services_used_count"].clip(lower=1)
    out["tickets_per_month"] = out["support_tickets_90d"] / 3.0
    return out


def split_data(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Bước 2: Chia tập Stratified Train/Test ngay từ đầu để tránh Data Leakage."""
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df[TARGET_COL]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Bước 3: Xây dựng pipeline tiền xử lý (chỉ fit trên Train).

    - Số: điền Median + thêm cột cờ is_missing (add_indicator=True) + StandardScaler (nếu cần).
    - Phân loại: điền Mode + OneHotEncoder.
    """
    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Bước 5: Khởi tạo Baseline (Logistic Regression) và mô hình cây (Random Forest)."""
    baseline = Pipeline(
        steps=[
            ("prep", build_preprocessor(scale_numeric=True)),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )

    rf = Pipeline(
        steps=[
            ("prep", build_preprocessor(scale_numeric=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=6,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    return {"LogisticRegression (Baseline)": baseline, "RandomForest": rf}


def cross_validate_models(
    models: dict[str, Pipeline], X_train: pd.DataFrame, y_train: pd.Series, cv_splits: int = 5
) -> pd.DataFrame:
    """Đánh giá các mô hình bằng Stratified K-Fold CV trên tập Train."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
    }

    records = []
    for name, pipe in models.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        records.append(
            {
                "model": name,
                "cv_roc_auc": float(np.mean(res["test_roc_auc"])),
                "cv_pr_auc": float(np.mean(res["test_pr_auc"])),
                "cv_f1": float(np.mean(res["test_f1"])),
                "cv_recall": float(np.mean(res["test_recall"])),
                "cv_precision": float(np.mean(res["test_precision"])),
            }
        )
    return pd.DataFrame(records).sort_values("cv_pr_auc", ascending=False)


def evaluate_on_test(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Bước 6: Fit mô hình tốt nhất trên toàn bộ Train và đánh giá duy nhất 1 lần trên Test."""
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    metrics = {
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "pr_auc": float(average_precision_score(y_test, probs)),
        "f1": float(f1_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "report": classification_report(y_test, preds, digits=3),
    }

    error_df = X_test.copy()
    error_df["y_true"] = y_test.values
    error_df["y_prob"] = np.round(probs, 3)
    error_df["y_pred"] = preds
    error_df["abs_error"] = np.abs(error_df["y_true"] - error_df["y_prob"])
    top_errors = error_df[error_df["y_true"] != error_df["y_pred"]].sort_values(
        "abs_error", ascending=False
    )

    return {"metrics": metrics, "top_errors": top_errors}


if __name__ == "__main__":
    data_path = Path(__file__).resolve().parents[1] / "sample_data" / "vingroup_customer_churn.csv"
    df = add_features(load_data(data_path))
    X_train, X_test, y_train, y_test = split_data(df)

    models = build_models()
    cv_summary = cross_validate_models(models, X_train, y_train)
    print("=== Cross-Validation Summary (Train Set) ===")
    print(cv_summary.to_string(index=False))

    best_name = cv_summary.iloc[0]["model"]
    print(f"\n=== Final Test Evaluation: {best_name} ===")
    result = evaluate_on_test(models[best_name], X_train, y_train, X_test, y_test)
    print(result["metrics"]["report"])
    print(
        f"ROC-AUC: {result['metrics']['roc_auc']:.3f} | "
        f"PR-AUC: {result['metrics']['pr_auc']:.3f}"
    )
    print("\n=== Top 5 Error Analysis Cases ===")
    print(result["top_errors"].head(5).to_string())
