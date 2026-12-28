"""
Train and evaluate three classification models for the Credit Scoring Model:
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

Saves:
- models/best_model.joblib       (best pipeline selected by ROC-AUC)
- models/model_metrics.json      (all metrics, confusion matrices, ROC curves, feature importance)
- reports/roc_curves.svg         (standalone SVG chart for GitHub README)
- reports/model_comparison.svg   (standalone SVG bar chart comparing all metrics)
- reports/feature_importance.svg (standalone SVG chart of top features)
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from feature_engineering import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    NUMERIC_FEATURES,
    add_engineered_features,
)
from generate_dataset import generate_credit_dataset

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "credit_data.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Create preprocessing pipeline for numeric and categorical columns."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def get_feature_names(pipeline: Pipeline) -> list[str]:
    """Extract transformed feature names from a fitted ColumnTransformer."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_names = [str(name) for name in cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES)]
    return list(NUMERIC_FEATURES) + cat_names


def extract_feature_importance(pipeline: Pipeline, model_name: str, top_n: int = 12) -> list[dict[str, Any]]:
    """Return normalized top feature importances or absolute coefficients."""
    clf = pipeline.named_steps["classifier"]
    names = get_feature_names(pipeline)

    if hasattr(clf, "feature_importances_"):
        raw_scores = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_scores = np.abs(np.asarray(clf.coef_, dtype=float).ravel())
    else:
        return []

    total = raw_scores.sum()
    norm_scores = raw_scores / total if total > 0 else raw_scores
    order = np.argsort(norm_scores)[::-1][:top_n]
    return [
        {"feature": names[int(i)], "importance": round(float(norm_scores[int(i)]), 4)}
        for i in order
    ]


def downsample_roc(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 80) -> list[dict[str, float]]:
    """Reduce ROC curve points while preserving endpoints for crisp rendering."""
    if len(fpr) <= max_points:
        indices = np.arange(len(fpr))
    else:
        indices = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
    return [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in indices]


def write_roc_svg(results: dict[str, dict[str, Any]], output_path: Path) -> None:
    """Write a clean standalone SVG plot comparing ROC curves."""
    colors = {
        "Logistic Regression": "#2563eb",
        "Decision Tree": "#f59e0b",
        "Random Forest": "#10b981",
    }
    w, h = 680, 420
    ml, mr, mt, mb = 64, 30, 52, 58
    pw, ph = w - ml - mr, h - mt - mb

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="12"/>',
        f'<text x="{w/2}" y="30" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">ROC Curve Comparison (Test Set)</text>',
    ]

    # Grid lines & ticks
    for step in range(6):
        val = step / 5.0
        gx = ml + val * pw
        gy = mt + (1 - val) * ph
        lines.append(f'<line x1="{gx:.1f}" y1="{mt}" x2="{gx:.1f}" y2="{mt+ph}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{gx:.1f}" y="{mt+ph+20}" text-anchor="middle" font-size="11" fill="#475569">{val:.1f}</text>')
        lines.append(f'<text x="{ml-10}" y="{gy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{val:.1f}</text>')

    # Diagonal random baseline
    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="6,5"/>')

    # Model ROC curves
    for name, info in results.items():
        pts = " ".join(
            f"{ml + p['fpr'] * pw:.1f},{mt + (1 - p['tpr']) * ph:.1f}"
            for p in info["roc_curve"]
        )
        color = colors.get(name, "#6366f1")
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{pts}"/>')

    # Axes frame & labels
    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1.2"/>')
    lines.append(f'<text x="{ml+pw/2}" y="{h-16}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">False Positive Rate</text>')
    lines.append(f'<text x="20" y="{mt+ph/2}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 20 {mt+ph/2})">True Positive Rate</text>')

    # Legend box
    lx, ly = ml + pw - 235, mt + ph - 98
    lines.append(f'<rect x="{lx}" y="{ly}" width="222" height="86" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    y_off = ly + 22
    for name, info in results.items():
        color = colors.get(name, "#6366f1")
        auc = info["metrics"]["roc_auc"]
        lines.append(f'<line x1="{lx+12}" y1="{y_off-4}" x2="{lx+30}" y2="{y_off-4}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<text x="{lx+38}" y="{y_off}" font-size="11.5" fill="#0f172a">{escape(name)} (AUC {auc:.3f})</text>')
        y_off += 21
    lines.append(f'<line x1="{lx+12}" y1="{y_off-4}" x2="{lx+30}" y2="{y_off-4}" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4,3"/>')
    lines.append(f'<text x="{lx+38}" y="{y_off}" font-size="11" fill="#64748b">Random Baseline (0.500)</text>')

    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_comparison_svg(results: dict[str, dict[str, Any]], output_path: Path) -> None:
    """Write a standalone SVG grouped bar chart comparing model evaluation metrics."""
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-Score"),
        ("roc_auc", "ROC-AUC"),
    ]
    colors = {
        "Logistic Regression": "#2563eb",
        "Decision Tree": "#f59e0b",
        "Random Forest": "#10b981",
    }
    w, h = 720, 400
    ml, mr, mt, mb = 60, 26, 62, 64
    pw, ph = w - ml - mr, h - mt - mb
    model_names = list(results.keys())
    group_w = pw / len(metric_keys)
    bar_w = min(28, (group_w - 22) / len(model_names))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="12"/>',
        f'<text x="{w/2}" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">Classification Model Comparison</text>',
    ]

    # Top legend
    lx = w / 2 - 205
    for name in model_names:
        c = colors.get(name, "#6366f1")
        lines.append(f'<rect x="{lx:.1f}" y="42" width="12" height="12" rx="3" fill="{c}"/>')
        lines.append(f'<text x="{lx+17:.1f}" y="52" font-size="11.5" fill="#334155">{escape(name)}</text>')
        lx += 145

    # Horizontal grid
    for step in range(6):
        val = step / 5.0
        gy = mt + (1 - val) * ph
        lines.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml+pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ml-10}" y="{gy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{val:.1f}</text>')

    # Grouped bars
    for g_idx, (key, label) in enumerate(metric_keys):
        cx = ml + g_idx * group_w + group_w / 2
        total_bw = bar_w * len(model_names) + 4 * (len(model_names) - 1)
        start_x = cx - total_bw / 2
        for m_idx, name in enumerate(model_names):
            val = results[name]["metrics"][key]
            bh = val * ph
            bx = start_x + m_idx * (bar_w + 4)
            by = mt + ph - bh
            c = colors.get(name, "#6366f1")
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{c}"/>')
            lines.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#1e293b">{val:.2f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{mt+ph+24}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{label}</text>')

    lines.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#94a3b8" stroke-width="1.2"/>')
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_feature_importance_svg(features: list[dict[str, Any]], model_name: str, output_path: Path) -> None:
    """Write a standalone SVG horizontal bar chart of top features."""
    items = features[:10]
    w, h = 700, 390
    ml, mr, mt, mb = 220, 48, 52, 34
    pw, ph = w - ml - mr, h - mt - mb
    max_val = max((f["importance"] for f in items), default=0.01)
    row_h = ph / max(len(items), 1)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="12"/>',
        f'<text x="{w/2}" y="30" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">Top 10 Features — {escape(model_name)}</text>',
    ]

    for idx, item in enumerate(items):
        y = mt + idx * row_h + 6
        bh = max(14, row_h - 12)
        bw = (item["importance"] / max_val) * pw
        label = item["feature"].replace("_", " ").title()
        lines.append(f'<text x="{ml-12}" y="{y+bh/2+4:.1f}" text-anchor="end" font-size="11.5" fill="#334155">{escape(label)}</text>')
        lines.append(f'<rect x="{ml}" y="{y:.1f}" width="{pw}" height="{bh:.1f}" rx="4" fill="#f1f5f9"/>')
        lines.append(f'<rect x="{ml}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="#4f46e5"/>')
        lines.append(f'<text x="{ml+bw+8:.1f}" y="{y+bh/2+4:.1f}" font-size="10.5" font-weight="600" fill="#1e293b">{item["importance"]*100:.1f}%</text>')

    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def train_and_evaluate() -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load or generate dataset
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df_raw = generate_credit_dataset()
        df_raw.to_csv(DATA_PATH, index=False)
    else:
        df_raw = pd.read_csv(DATA_PATH)

    # 2. Apply shared feature engineering
    df_fe = add_engineered_features(df_raw)
    X = df_fe[ALL_MODEL_FEATURES]
    y = df_fe["creditworthy"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # 3. Define candidate classifiers
    candidates = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            True,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42
            ),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=220,
                max_depth=10,
                min_samples_leaf=8,
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
            ),
            False,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    print("=" * 72)
    print("CreditWise — Credit Scoring Model Training & Evaluation")
    print(f"Dataset: {len(df_raw)} samples | Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"Total features: {len(ALL_MODEL_FEATURES)} (including {len(ENGINEERED_FEATURES)} engineered)")
    print("=" * 72)

    for name, (estimator, scale_num) in candidates.items():
        pipeline = Pipeline(
            [
                ("preprocessor", build_preprocessor(scale_numeric=scale_num)),
                ("classifier", estimator),
            ]
        )
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores.std()), 4),
        }

        results[name] = {
            "metrics": metrics,
            "confusion_matrix": cm.tolist(),
            "roc_curve": downsample_roc(fpr, tpr),
            "feature_importance": extract_feature_importance(pipeline, name, top_n=12),
            "classification_report": classification_report(
                y_test, y_pred, target_names=["High Risk (0)", "Creditworthy (1)"]
            ),
        }

        print(f"\n[{name}]")
        print(
            f"  Accuracy: {metrics['accuracy']:.4f} | Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | F1: {metrics['f1_score']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']:.4f} | CV AUC: {metrics['cv_roc_auc_mean']:.4f} ± {metrics['cv_roc_auc_std']:.4f}"
        )
        print(f"  Confusion Matrix [[TN, FP], [FN, TP]]: {cm.tolist()}")

    # 4. Select best model by test ROC-AUC
    best_model_name = max(results, key=lambda k: results[k]["metrics"]["roc_auc"])
    best_pipeline = fitted_pipelines[best_model_name]

    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_pipeline, model_path)

    # Save metadata summary (drop verbose text report? Keep concise copy for docs)
    payload = {
        "best_model": best_model_name,
        "dataset": {
            "total_samples": int(len(df_raw)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "good_ratio": round(float((y == 1).mean()), 4),
            "risk_ratio": round(float((y == 0).mean()), 4),
            "total_features": len(ALL_MODEL_FEATURES),
            "engineered_features": ENGINEERED_FEATURES,
            "missing_values_imputed": int(df_raw.isna().sum().sum()),
        },
        "models": results,
    }
    metrics_path = MODELS_DIR / "model_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 5. Generate standalone SVG visual reports
    write_roc_svg(results, REPORTS_DIR / "roc_curves.svg")
    write_comparison_svg(results, REPORTS_DIR / "model_comparison.svg")
    write_feature_importance_svg(
        results[best_model_name]["feature_importance"],
        best_model_name,
        REPORTS_DIR / "feature_importance.svg",
    )

    print("\n" + "=" * 72)
    print(f"BEST MODEL: {best_model_name} (ROC-AUC = {results[best_model_name]['metrics']['roc_auc']:.4f})")
    print(f"Saved model   -> {model_path}")
    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved charts  -> {REPORTS_DIR}")
    print("=" * 72)

    return payload


if __name__ == "__main__":
    train_and_evaluate()
