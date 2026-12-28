import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from tabpfn import TabPFNClassifier

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)


def load_heart_data():
    try:
        from ucimlrepo import fetch_ucirepo
        heart = fetch_ucirepo(id=45)
        X = heart.data.features.copy()
        y = (heart.data.targets.iloc[:, 0] > 0).astype(int)
        print("Loaded UCI Heart Disease dataset via ucimlrepo.")
    except Exception:
        df = pd.read_csv("data/heart.csv")
        target_col = "target" if "target" in df.columns else df.columns[-1]
        X = df.drop(columns=[target_col]).copy()
        y = (df[target_col] > 0).astype(int)
        print("Loaded dataset from local data/heart.csv.")
    X = X.apply(pd.to_numeric, errors="coerce")
    return X, y


def main():
    X, y = load_heart_data()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model_names = [
        "Logistic Regression",
        "SVM (RBF)",
        "Random Forest",
        "TabPFN (All Features)",
        "TabPFN + LassoCV",
    ]
    metrics = {m: {k: [] for k in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]} for m in model_names}

    print("\nRunning 5-Fold Stratified Cross-Validation...")
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        print(f"  Fold {fold}/5...")
        X_train_raw, X_test_raw = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Fit imputer ONLY on training fold to prevent data leakage
        imputer = SimpleImputer(strategy="median")
        X_train = pd.DataFrame(imputer.fit_transform(X_train_raw), columns=X.columns)
        X_test = pd.DataFrame(imputer.transform(X_test_raw), columns=X.columns)

        # LassoCV feature selection ONLY on training fold
        scaler = StandardScaler()
        lasso = LassoCV(cv=5, random_state=42).fit(scaler.fit_transform(X_train), y_train)
        selector = SelectFromModel(lasso, prefit=True)
        selected_cols = X_train.columns[selector.get_support()].tolist()
        if len(selected_cols) == 0:
            selected_cols = X_train.columns.tolist()

        models = {
            "Logistic Regression": (
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                X_train, X_test,
            ),
            "SVM (RBF)": (
                make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=42)),
                X_train, X_test,
            ),
            "Random Forest": (
                RandomForestClassifier(n_estimators=200, random_state=42),
                X_train, X_test,
            ),
            "TabPFN (All Features)": (
                TabPFNClassifier(model_path="tabpfn-v2-classifier.ckpt", device="cpu", random_state=42),
                X_train, X_test,
            ),
            "TabPFN + LassoCV": (
                TabPFNClassifier(model_path="tabpfn-v2-classifier.ckpt", device="cpu", random_state=42),
                X_train[selected_cols], X_test[selected_cols],
            ),
        }

        for name, (model, Xtr, Xte) in models.items():
            model.fit(Xtr, y_train)
            preds = model.predict(Xte)
            probs = model.predict_proba(Xte)[:, 1]

            metrics[name]["Accuracy"].append(accuracy_score(y_test, preds) * 100)
            metrics[name]["Precision"].append(precision_score(y_test, preds) * 100)
            metrics[name]["Recall"].append(recall_score(y_test, preds) * 100)
            metrics[name]["F1"].append(f1_score(y_test, preds) * 100)
            metrics[name]["ROC-AUC"].append(roc_auc_score(y_test, probs) * 100)

    # Build summary table
    summary_rows = []
    plot_rows = []
    for name in model_names:
        row = {"Model": name}
        for k in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
            mean_v = np.mean(metrics[name][k])
            std_v = np.std(metrics[name][k])
            row[k] = f"{mean_v:.2f}% ± {std_v:.2f}%"
            plot_rows.append({"Model": name, "Metric": k, "Mean": mean_v})
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    print("\n=== 5-FOLD CROSS-VALIDATION RESULTS (MEAN ± STD) ===")
    print(summary_df.to_string(index=False))
    summary_df.to_csv("outputs/cv_5fold_results.csv", index=False)

    # Plot chart
    plot_df = pd.DataFrame(plot_rows)
    plt.figure(figsize=(11, 5))
    sns.barplot(data=plot_df, x="Metric", y="Mean", hue="Model")
    plt.ylim(60, 100)
    plt.ylabel("Mean Score (%)")
    plt.title("5-Fold Cross-Validation Performance Comparison")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig("outputs/cv_5fold_comparison.png", dpi=200)
    plt.close()
    print("\nSaved outputs/cv_5fold_results.csv and outputs/cv_5fold_comparison.png.")


if __name__ == "__main__":
    main()