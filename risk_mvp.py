# risk_mvp.py
# End-to-end credit risk scoring (no server, no fuss).
# Features:
# - Synthetic data generator
# - Train/test split, metrics (ROC AUC, PR AUC, report, confusion matrix)
# - Optional K-fold CV
# - Feature importance: permutation importance; LR coefficients if using LogisticRegression
# - Saves pipeline with preprocessing; CLI predict on CSV
#
# Usage examples:
#   python risk_mvp.py --generate-data data.csv
#   python risk_mvp.py --train data.csv --model model.joblib
#   python risk_mvp.py --train data.csv --model model.joblib --kfold 5 --perm-imp
#   python risk_mvp.py --train data.csv --model model_lr.joblib --model-type lr --kfold 5
#   python risk_mvp.py --make-new data.csv --out new_applications.csv
#   python risk_mvp.py --predict new_applications.csv --model model.joblib --out preds.csv
#   python risk_mvp.py --quick-demo

import argparse, os, sys, textwrap
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report, confusion_matrix
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance

import joblib

RNG = np.random.default_rng(42)


# -----------------------------
# Data generation
# -----------------------------
def generate_synthetic_csv(path: str, n=5000):
    """Generate a synthetic credit dataset."""
    # Numeric features
    income = RNG.lognormal(mean=10.5, sigma=0.5, size=n)  # ~ salaries
    age = RNG.integers(18, 70, size=n)
    credit_score = np.clip(RNG.normal(650, 70, size=n), 300, 850)
    loan_amount = RNG.lognormal(mean=10.0, sigma=0.7, size=n)
    term_months = RNG.choice([12, 24, 36, 48, 60], size=n, p=[0.1, 0.2, 0.35, 0.25, 0.1])
    dti = np.clip(RNG.normal(0.35, 0.15, size=n), 0.0, 1.2)  # debt-to-income
    late_payments = RNG.poisson(lam=0.6, size=n)

    # Categorical features
    employment_len = RNG.choice(
        ["<1y", "1-3y", "3-5y", "5-10y", ">10y"], size=n, p=[0.15, 0.25, 0.25, 0.2, 0.15]
    )
    home_ownership = RNG.choice(["RENT", "MORTGAGE", "OWN", "OTHER"], size=n, p=[0.45, 0.4, 0.13, 0.02])
    purpose = RNG.choice(
        ["debt_consolidation", "small_business", "home_improvement", "car", "education", "medical", "other"],
        size=n, p=[0.35, 0.1, 0.12, 0.15, 0.08, 0.05, 0.15]
    )

    # Nonlinear default probability (make it realistic-ish)
    base = (
        0.10
        + 0.20 * (loan_amount / loan_amount.max())
        + 0.25 * (dti > 0.45)
        + 0.15 * (credit_score < 600)
        + 0.10 * (late_payments >= 2)
        + 0.05 * (purpose == "small_business")
        + 0.05 * (home_ownership == "RENT")
    )
    base += np.where(term_months >= 48, 0.05, 0.0)
    base += np.where(income < np.percentile(income, 20), 0.05, 0.0)
    base = np.clip(base, 0.01, 0.9)
    default = RNG.binomial(1, base)

    df = pd.DataFrame({
        "income": income.round(0),
        "age": age,
        "credit_score": credit_score.round(0),
        "loan_amount": loan_amount.round(0),
        "term_months": term_months,
        "dti": dti.round(2),
        "late_payments": late_payments,
        "employment_len": employment_len,
        "home_ownership": home_ownership,
        "purpose": purpose,
        "default": default,
    })
    df.to_csv(path, index=False)
    print(f"Generated synthetic dataset -> {path}  (rows={len(df)})")


# -----------------------------
# Training utilities
# -----------------------------
def build_preprocessor(X: pd.DataFrame):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),  # sparse-friendly
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )
    return pre, num_cols, cat_cols


def kfold_auc(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, k: int = 5):
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"K-fold ROC AUC: mean={scores.mean():.3f} ± {scores.std():.3f}  ({k}-fold)")
    return scores


def train_model(csv_path: str, model_path: str, model_type: str = "rf",
                kfold: int | None = None, do_perm_imp: bool = False):
    df = pd.read_csv(csv_path)
    if "default" not in df.columns:
        raise SystemExit("ERROR: 'default' column missing (target).")

    y = df["default"].astype(int)
    X = df.drop(columns=["default"])

    pre, num_cols, cat_cols = build_preprocessor(X)

    # Model choice
    if model_type.lower() == "lr":
        clf = LogisticRegression(max_iter=2000, n_jobs=-1)
    else:
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            class_weight="balanced_subsample",
            random_state=42,
        )

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])

    # Optional CV before final fit
    if kfold and kfold > 1:
        _ = kfold_auc(pipe, X, y, k=kfold)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    roc = roc_auc_score(y_test, proba)
    pr = average_precision_score(y_test, proba)
    print(f"ROC AUC: {roc:.3f}  |  PR AUC: {pr:.3f}")
    print("Classification report:\n", classification_report(y_test, preds, digits=3))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))

    # Score distribution chart (lazy import so other commands don't load matplotlib)
    try:
        import matplotlib.pyplot as plt  # lazy
        plt.figure()
        plt.hist(proba[y_test == 0], bins=30, alpha=0.7, label="non-default")
        plt.hist(proba[y_test == 1], bins=30, alpha=0.7, label="default")
        plt.xlabel("Predicted default probability")
        plt.ylabel("Count")
        plt.legend()
        plt.title("Score distribution")
        plt.tight_layout()
        chart_path = os.path.splitext(model_path)[0] + "_scores.png"
        plt.savefig(chart_path, dpi=120)
        print(f"Saved chart -> {chart_path}")
    except Exception as e:
        print(f"(Chart skipped: {e})")

    # Feature importance
    feat_names = pipe.named_steps["pre"].get_feature_names_out()

    if isinstance(clf, LogisticRegression):
        try:
            import numpy as np
            coefs = pd.Series(pipe.named_steps["clf"].coef_.ravel(), index=feat_names)
            lr_csv = os.path.splitext(model_path)[0] + "_lr_coeffs.csv"
            coefs.sort_values(key=np.abs, ascending=False).to_csv(lr_csv)
            print(f"Saved LR coefficients -> {lr_csv}")
        except Exception as e:
            print(f"(LR coefficients skipped: {e})")

    if do_perm_imp:
        try:
            result = permutation_importance(
                pipe, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1
            )
            imp = pd.Series(result.importances_mean, index=feat_names).sort_values(ascending=False)
            imp_csv = os.path.splitext(model_path)[0] + "_feat_importance.csv"
            imp.to_csv(imp_csv)
            print(f"Saved permutation importance -> {imp_csv}")
        except Exception as e:
            print(f"(Permutation importance skipped: {e})")

    # Save model bundle
    joblib.dump({
        "pipeline": pipe,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "version": "1.1",
        "model_type": model_type.lower(),
        "roc_auc": float(roc),
        "pr_auc": float(pr),
    }, model_path)
    print(f"Saved model -> {model_path}")


# -----------------------------
# Prediction
# -----------------------------
def predict_csv(model_path: str, in_csv: str, out_csv: str):
    bundle = joblib.load(model_path)
    pipe = bundle["pipeline"]

    df = pd.read_csv(in_csv)
    proba = pipe.predict_proba(df)[:, 1]
    preds = (proba >= 0.5).astype(int)

    out = df.copy()
    out["default_prob"] = proba
    out["default_pred"] = preds
    out.to_csv(out_csv, index=False)
    print(f"Wrote predictions -> {out_csv}  (rows={len(out)})")


# -----------------------------
# Helpers
# -----------------------------
def make_new_from_training(train_csv: str, out_csv: str, n: int = 10):
    df = pd.read_csv(train_csv)
    if "default" in df.columns:
        df = df.drop(columns=["default"])
    df.head(n).to_csv(out_csv, index=False)
    print(f"Created sample applications -> {out_csv} (rows={n})")


def quick_demo(tmp_dir="."):
    data_csv = os.path.join(tmp_dir, "data.csv")
    model_p = os.path.join(tmp_dir, "model.joblib")
    new_csv = os.path.join(tmp_dir, "new_apps.csv")
    preds_csv = os.path.join(tmp_dir, "preds.csv")

    generate_synthetic_csv(data_csv, n=3000)
    train_model(data_csv, model_p, model_type="rf", kfold=5, do_perm_imp=True)
    make_new_from_training(data_csv, new_csv, n=10)
    predict_csv(model_p, new_csv, preds_csv)
    print("Quick demo done.")


# -----------------------------
# CLI
# -----------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Credit Risk Scoring MVP (tabular, end-to-end).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python risk_mvp.py --generate-data data.csv
          python risk_mvp.py --train data.csv --model model.joblib
          python risk_mvp.py --train data.csv --model model.joblib --model-type lr --kfold 5 --perm-imp
          python risk_mvp.py --make-new data.csv --out new_applications.csv
          python risk_mvp.py --predict new_applications.csv --model model.joblib --out preds.csv
          python risk_mvp.py --quick-demo
        """)
    )
    ap.add_argument("--generate-data", metavar="CSV", help="Generate synthetic dataset to CSV")
    ap.add_argument("--train", metavar="CSV", help="Train on dataset CSV (must include 'default')")
    ap.add_argument("--model", metavar="PATH", default="model.joblib", help="Path to save/load model")
    ap.add_argument("--model-type", choices=["rf", "lr"], default="rf", help="Model type: RandomForest or LogisticRegression")
    ap.add_argument("--kfold", type=int, default=None, help="Run K-fold ROC AUC (e.g., 5)")
    ap.add_argument("--perm-imp", action="store_true", help="Save permutation importance on test set")
    ap.add_argument("--make-new", metavar="TRAIN_CSV", help="Create new_applications.csv from training CSV (drops 'default')")
    ap.add_argument("--out", metavar="CSV", default="preds.csv", help="Output CSV for predictions / for --make-new")
    ap.add_argument("--predict", metavar="CSV", help="Predict on new CSV (same columns as training, no 'default')")
    ap.add_argument("--quick-demo", action="store_true", help="Run end-to-end demo")

    args = ap.parse_args()

    if args.quick_demo:
        quick_demo()
        return

    if args.generate_data:
        generate_synthetic_csv(args.generate_data)
        return

    if args.make_new:
        make_new_from_training(args.make_new, args.out)
        return

    if args.train:
        train_model(args.train, args.model, model_type=args.model_type, kfold=args.kfold, do_perm_imp=args.perm_imp)
        return

    if args.predict:
        if not os.path.exists(args.model):
            print(f"Model file not found: {args.model}", file=sys.stderr)
            sys.exit(1)
        predict_csv(args.model, args.predict, args.out)
        return

    ap.print_help()


if __name__ == "__main__":
    main()
