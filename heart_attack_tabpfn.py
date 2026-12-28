import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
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
    roc_curve,
    confusion_matrix,
    classification_report,
)
from tabpfn import TabPFNClassifier

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)


# ---------------------------------------------------------
# 1. LOAD UCI HEART DISEASE DATASET (CLEVELAND, 303 ROWS)
# ---------------------------------------------------------
def load_heart_data():
    """Loads Cleveland dataset from ucimlrepo or local data/heart.csv."""
    try:
        from ucimlrepo import fetch_ucirepo
        heart = fetch_ucirepo(id=45)
        X = heart.data.features.copy()
        y_raw = heart.data.targets.iloc[:, 0]
        # Binary target: 0 = no disease, 1 = heart disease (values 1-4 -> 1)
        y = (y_raw > 0).astype(int)
        print("Loaded UCI Heart Disease dataset via ucimlrepo.")
    except Exception:
        df = pd.read_csv("data/heart.csv")
        target_col = "target" if "target" in df.columns else df.columns[-1]
        X = df.drop(columns=[target_col]).copy()
        y = (df[target_col] > 0).astype(int)
        print("Loaded dataset from local data/heart.csv.")

    # Ensure numeric types (UCI encodes missing values as '?')
    X = X.apply(pd.to_numeric, errors="coerce")
    return X, y


# ---------------------------------------------------------
# 2. FUZZY LOGIC RISK INTERPRETATION LAYER
# ---------------------------------------------------------
def triangular_mf(x, a, b, c):
    """Triangular membership function for fuzzy sets."""
    if x <= a or x >= c:
        return 0.0
    elif x <= b:
        return (x - a) / (b - a) if b != a else 1.0
    else:
        return (c - x) / (c - b) if c != b else 1.0


def fuzzy_risk_level(prob, age):
    """
    Maps TabPFN predicted probability (0-1) and patient age
    to a crisp fuzzy risk score (0-100) and risk label.
    Matches the age + score rule logic in Chapter 5 of the report.
    """
    # Fuzzify probability
    p_low = triangular_mf(prob, -0.1, 0.0, 0.45)
    p_med = triangular_mf(prob, 0.25, 0.50, 0.75)
    p_high = triangular_mf(prob, 0.55, 1.0, 1.1)

    # Fuzzify age
    a_young = triangular_mf(age, 0, 25, 45)
    a_mid = triangular_mf(age, 35, 52, 68)
    a_old = triangular_mf(age, 58, 75, 120)

    # Rule strengths (Mamdani-style min/max)
    r_low = max(min(p_low, a_young), min(p_low, a_mid), min(p_med, a_young))
    r_med = max(min(p_low, a_old), min(p_med, a_mid), min(p_high, a_young))
    r_high = max(min(p_med, a_old), min(p_high, a_mid), min(p_high, a_old))

    # Centroid defuzzification with representative risk values (20, 55, 88)
    denom = r_low + r_med + r_high
    score = (20 * r_low + 55 * r_med + 88 * r_high) / denom if denom > 0 else prob * 100

    if score < 38:
        label = "Low Risk"
    elif score < 68:
        label = "Moderate Risk"
    else:
        label = "High Risk"

    return round(score, 2), label


# ---------------------------------------------------------
# 3. MAIN PIPELINE
# ---------------------------------------------------------
def main():
    X, y = load_heart_data()
    print(f"Dataset shape: {X.shape}, Target distribution:\n{y.value_counts().to_dict()}\n")

    # Handle missing values using median imputation
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    # Stratified 80/20 split (keeps disease ratio balanced)
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.20, random_state=42, stratify=y
    )

    # Keep patient age for fuzzy inference later
    test_ages = X_test["age"].values if "age" in X_test.columns else np.full(len(X_test), 50)

    # --- Phase 2: LassoCV Feature Selection (for comparison) ---
    scaler_for_lasso = StandardScaler()
    X_train_scaled = scaler_for_lasso.fit_transform(X_train)
    X_test_scaled = scaler_for_lasso.transform(X_test)

    lasso = LassoCV(cv=5, random_state=42).fit(X_train_scaled, y_train)
    selector = SelectFromModel(lasso, prefit=True)
    selected_cols = X_train.columns[selector.get_support()].tolist()
    print(f"LassoCV selected {len(selected_cols)}/{X_train.shape[1]} features: {selected_cols}\n")

    # --- Phase 3: Train & Evaluate Models ---
    # TabPFN expects raw (unscaled) features and uses the local v2 checkpoint (no token needed).
    models = {
        "Logistic Regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            X_train, X_test
        ),
        "SVM (RBF)": (
            make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=42)),
            X_train, X_test
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=42),
            X_train, X_test
        ),
        "TabPFN (All Features)": (
            TabPFNClassifier(model_path="tabpfn-v2-classifier.ckpt", device="cpu", random_state=42),
            X_train, X_test
        ),
        "TabPFN + LassoCV": (
            TabPFNClassifier(model_path="tabpfn-v2-classifier.ckpt", device="cpu", random_state=42),
            X_train[selected_cols], X_test[selected_cols]
        ),
    }

    results = []
    roc_data = {}
    best_model_name = "TabPFN (All Features)"
    best_probs = None
    best_preds = None

    for name, (model, Xtr, Xte) in models.items():
        model.fit(Xtr, y_train)
        preds = model.predict(Xte)
        probs = model.predict_proba(Xte)[:, 1]

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)

        results.append({
            "Model": name,
            "Accuracy": round(acc * 100, 2),
            "Precision": round(prec * 100, 2),
            "Recall": round(rec * 100, 2),
            "F1-Score": round(f1 * 100, 2),
            "ROC-AUC": round(auc * 100, 2),
        })
        roc_data[name] = (probs, auc)

        if name == best_model_name:
            best_probs = probs
            best_preds = preds

    # Print comparison table
    results_df = pd.DataFrame(results)
    print("=== MODEL COMPARISON TABLE (%) ===")
    print(results_df.to_string(index=False))
    results_df.to_csv("outputs/model_comparison.csv", index=False)

    print(f"\n=== CLASSIFICATION REPORT: {best_model_name} ===")
    print(classification_report(y_test, best_preds, target_names=["No Disease (0)", "Disease (1)"]))

    # --- Phase 4: Fuzzy Logic Risk Prediction (Sample Patients) ---
    print("=== SAMPLE FUZZY RISK PREDICTIONS (First 10 Test Patients) ===")
    fuzzy_rows = []
    for i in range(min(10, len(X_test))):
        score, label = fuzzy_risk_level(best_probs[i], test_ages[i])
        fuzzy_rows.append({
            "Patient": i + 1,
            "Age": int(test_ages[i]),
            "TabPFN_Prob": round(float(best_probs[i]), 3),
            "Fuzzy_Score": score,
            "Risk_Level": label,
            "Actual": int(y_test.iloc[i]),
        })
    print(pd.DataFrame(fuzzy_rows).to_string(index=False))

    # ---------------------------------------------------------
    # 4. GENERATE & SAVE PLOTS
    # ---------------------------------------------------------
    # A) Confusion Matrix
    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Disease (0)", "Disease (1)"],
        yticklabels=["No Disease (0)", "Disease (1)"]
    )
    plt.title(f"Confusion Matrix — {best_model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix_tabpfn.png", dpi=200)
    plt.close()

    # B) ROC Curves
    plt.figure(figsize=(7, 5))
    for name, (probs, auc) in roc_data.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("outputs/roc_curves.png", dpi=200)
    plt.close()

    # C) Bar Chart Comparison
    melted = results_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"])
    plt.figure(figsize=(10, 5))
    sns.barplot(data=melted, x="variable", y="value", hue="Model")
    plt.ylim(50, 100)
    plt.xlabel("Metric")
    plt.ylabel("Score (%)")
    plt.title("Model Performance Comparison (UCI Heart Disease Dataset)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig("outputs/model_comparison.png", dpi=200)
    plt.close()

    print("\nSaved charts and CSV to outputs/.")


if __name__ == "__main__":
    main()