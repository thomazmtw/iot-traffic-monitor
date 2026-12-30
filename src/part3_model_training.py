"""PART 3 (Member 3): 10-model benchmark, fit check, GridSearchCV, learning curve, F1 proof and model export."""
import os, time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier, ExtraTreesClassifier,
    HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, learning_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from part1_data_cleaning import BASE_DIR, TARGET_COL, resolve_raw_file


# ==============================================================================
# PART 3 (TEAM MEMBER 3): 10-MODEL BENCHMARK, OVERFITTING/UNDERFITTING CHECK,
#                         GRIDSEARCHCV TUNING, LEARNING CURVE & F1 PROOF
# ==============================================================================
def compute_f1_metrics_step_by_step(y_true_str, y_pred_str, class_names, normal_classes):
    """Calculate TP, FP, FN, Precision, Recall, Per-Class F1, Macro F1 & Accuracy from CM."""
    cm = confusion_matrix(y_true_str, y_pred_str, labels=class_names)
    rows, f1_exact, tot_tp, tot_fp, tot_fn = [], [], 0, 0, 0
    for i, cls_name in enumerate(class_names):
        tp, fp, fn = int(cm[i, i]), int(cm[:, i].sum() - cm[i, i]), int(cm[i, :].sum() - cm[i, i])
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        tot_tp += tp; tot_fp += fp; tot_fn += fn; f1_exact.append(f1)
        rows.append({"Class": cls_name, "Support": int(cm[i, :].sum()), "TP": tp, "FP": fp, "FN": fn,
                     "Precision": round(p, 4), "Recall": round(r, 4), "F1_Score": round(f1, 4)})
    n = len(y_true_str)
    acc, macro_f1 = tot_tp / n, sum(f1_exact) / len(class_names)
    mp, mr = tot_tp / (tot_tp + tot_fp), tot_tp / (tot_tp + tot_fn)
    micro_f1 = 2 * mp * mr / (mp + mr)
    bin_acc = accuracy_score([0 if c in normal_classes else 1 for c in y_true_str], [0 if c in normal_classes else 1 for c in y_pred_str])
    assert abs(macro_f1 - f1_score(y_true_str, y_pred_str, labels=class_names, average="macro", zero_division=0)) < 1e-9
    return pd.DataFrame(rows), {"total_samples": n, "total_tp": tot_tp, "accuracy": acc, "macro_f1": macro_f1, "micro_f1": micro_f1, "binary_accuracy": bin_acc}


def _fit_sw(est, X, y, sw, supports_sw):
    if not supports_sw or sw is None:
        return est.fit(X, y)
    kw = {f"{est.steps[-1][0]}__sample_weight": sw} if isinstance(est, Pipeline) else {"sample_weight": sw}
    return est.fit(X, y, **kw)


def run_part3_train(base_dir=BASE_DIR):
    """Run Part 3: 10-Model Benchmark, Overfitting Check, GridSearchCV, Learning Curve & Export."""
    ready_dir, models_dir, out_dir = os.path.join(base_dir, "data", "ready"), os.path.join(base_dir, "models"), os.path.join(base_dir, "outputs")
    os.makedirs(models_dir, exist_ok=True); os.makedirs(out_dir, exist_ok=True)

    bundle = joblib.load(os.path.join(ready_dir, "encoders.joblib"))
    features, enc, normal_classes = bundle["features"], bundle["target_encoder"], bundle["normal_classes"]
    train_df, test_df = pd.read_csv(os.path.join(ready_dir, "train.csv")), pd.read_csv(os.path.join(ready_dir, "test.csv"))
    X_tr, y_tr, X_te, y_te = train_df[features], train_df["target_id"], test_df[features], test_df["target_id"]
    sw = train_df["sample_weight"].values if "sample_weight" in train_df.columns else None
    y_te_str = enc.inverse_transform(y_te)
    y_bin_true = [0 if c in normal_classes else 1 for c in y_te_str]

    candidates = {
        "HistGradientBoosting": ("Histogram Boosting", HistGradientBoostingClassifier(random_state=42), True),
        "ExtraTrees": ("Tree Ensemble (Randomized)", ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1), True),
        "RandomForest": ("Tree Ensemble (Bagging)", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1), True),
        "KNN (k=5)": ("Distance-Based", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=-1)), False),
        "DecisionTree": ("Single Decision Tree", DecisionTreeClassifier(random_state=42), True),
        "MLP NeuralNet": ("Neural Network (MLP)", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, early_stopping=True, random_state=42)), False),
        "AdaBoost": ("Adaptive Boosting", AdaBoostClassifier(n_estimators=100, random_state=42), True),
        "LogisticRegression": ("Linear Classifier", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)), True),
        "LinearSVC": ("Support Vector Machine", make_pipeline(StandardScaler(), LinearSVC(random_state=42)), True),
        "GaussianNB": ("Probabilistic (Naive Bayes)", make_pipeline(StandardScaler(), GaussianNB()), True),
    }

    results, fit_rows, best = [], [], (-1.0, None, None, None)
    for name, (family, clf, sup_sw) in candidates.items():
        t0 = time.perf_counter(); _fit_sw(clf, X_tr, y_tr, sw, sup_sw); tr_s = time.perf_counter() - t0
        p_tr = clf.predict(X_tr); tr_acc, tr_mf1 = accuracy_score(y_tr, p_tr), f1_score(y_tr, p_tr, average="macro")
        t1 = time.perf_counter(); pred = clf.predict(X_te); pr_s = time.perf_counter() - t1
        acc, mf1, wf1 = accuracy_score(y_te, pred), f1_score(y_te, pred, average="macro"), f1_score(y_te, pred, average="weighted")
        b_acc = accuracy_score(y_bin_true, [0 if c in normal_classes else 1 for c in enc.inverse_transform(pred)])
        acc_gap, f1_gap = tr_acc - acc, tr_mf1 - mf1
        fit_status = "Underfitting (High Bias)" if (tr_mf1 < 0.85 and mf1 < 0.85) else ("Overfitting (High Variance)" if (f1_gap > 0.05 or acc_gap > 0.05) else "Good Fit")
        fit_rows.append({"Model": name, "Family": family, "Train_Accuracy": round(tr_acc, 4), "Test_Accuracy": round(acc, 4), "Acc_Gap": round(acc_gap, 4),
                         "Train_Macro_F1": round(tr_mf1, 4), "Test_Macro_F1": round(mf1, 4), "F1_Gap": round(f1_gap, 4), "Fit_Diagnosis": fit_status})
        results.append({"Model": name, "Family": family, "Weighted_Training": "Yes (sample_weight)" if (sup_sw and sw is not None) else "No",
                        "Accuracy": round(acc, 4), "Macro_F1": round(mf1, 4), "Weighted_F1": round(wf1, 4),
                        "Binary_Accuracy": round(b_acc, 4), "Train_Time_s": round(tr_s, 2), "Predict_Time_s": round(pr_s, 3)})
        if mf1 > best[0]:
            best = (mf1, name, clf, pred)

    best_mf1, best_name, best_model, best_pred = best
    res_df = pd.DataFrame(results).sort_values("Macro_F1", ascending=False).reset_index(drop=True)
    res_df.to_csv(os.path.join(out_dir, "model_comparison.csv"), index=False)
    pd.DataFrame(fit_rows).sort_values("Test_Macro_F1", ascending=False).to_csv(os.path.join(out_dir, "overfit_underfit_report.csv"), index=False)

    tune_grids = {
        "KNN (k=5)": (make_pipeline(StandardScaler(), KNeighborsClassifier(n_jobs=-1)), {"kneighborsclassifier__n_neighbors": [3, 5, 7], "kneighborsclassifier__weights": ["uniform", "distance"], "kneighborsclassifier__p": [1, 2]}, False),
        "ExtraTrees": (ExtraTreesClassifier(random_state=42, n_jobs=-1), {"n_estimators": [100, 200], "max_depth": [None, 25], "min_samples_leaf": [1, 2]}, True),
        "DecisionTree": (DecisionTreeClassifier(random_state=42), {"criterion": ["gini", "entropy"], "max_depth": [None, 15, 25], "min_samples_leaf": [1, 2, 5]}, True),
        "HistGradientBoosting": (HistGradientBoostingClassifier(random_state=42), {"learning_rate": [0.08, 0.12], "max_iter": [100, 200], "min_samples_leaf": [5, 10, 15]}, True),
    }
    cv_mf1, best_params = None, {}
    if best_name in tune_grids:
        est, grid_p, sup_sw = tune_grids[best_name]
        gs = GridSearchCV(est, grid_p, scoring="f1_macro", cv=StratifiedKFold(3, shuffle=True, random_state=42), n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr, sample_weight=sw) if (sup_sw and sw is not None) else gs.fit(X_tr, y_tr)
        pd.DataFrame([{**{k.split("__")[-1]: v for k, v in p.items()}, "CV_Macro_F1": round(float(s), 4), "Rank": int(r)}
                      for p, s, r in zip(gs.cv_results_["params"], gs.cv_results_["mean_test_score"], gs.cv_results_["rank_test_score"])]
                     ).sort_values("Rank").to_csv(os.path.join(out_dir, "tuning_results.csv"), index=False)
        t_pred = gs.best_estimator_.predict(X_te)
        t_mf1 = f1_score(y_te, t_pred, average="macro")
        cv_mf1, best_params = round(float(gs.best_score_), 4), {k.split("__")[-1]: v for k, v in gs.best_params_.items()}
        if t_mf1 >= best_mf1:
            best_model, best_pred, best_mf1, best_name = gs.best_estimator_, t_pred, t_mf1, f"{best_name} (Tuned)"

    class_names = enc.classes_.tolist()
    best_pred_str = enc.inverse_transform(best_pred)
    f1_tbl, m_sum = compute_f1_metrics_step_by_step(y_te_str, best_pred_str, class_names, normal_classes)
    f1_tbl.to_csv(os.path.join(out_dir, "f1_calculation_breakdown.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    pdf = res_df.sort_values("Macro_F1", ascending=True)
    ax.barh(pdf["Model"], pdf["Macro_F1"] * 100, color="#2a9d8f", label="Macro F1 (%)"); ax.set_xlim(0, 108); ax.set_title("10-Model Macro F1 Comparison")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "model_comparison.png"), dpi=140); plt.close()

    fig, ax = plt.subplots(figsize=(9, 7.5))
    ConfusionMatrixDisplay(confusion_matrix(y_te_str, best_pred_str, labels=class_names), display_labels=class_names).plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    plt.title(f"Confusion Matrix - {best_name}"); plt.tight_layout(); plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=140); plt.close()

    lc_sizes, lc_tr, lc_val = learning_curve(
        best_model, X_tr, y_tr, train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0],
        cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro", n_jobs=-1,
        params={"sample_weight": sw} if (sw is not None and not isinstance(best_model, Pipeline)) else None,
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(lc_sizes, lc_tr.mean(1) * 100, "o-", color="#38bdf8", label="Training Macro F1 (%)")
    ax.plot(lc_sizes, lc_val.mean(1) * 100, "s-", color="#14b8a6", label="5-Fold CV Macro F1 (%)")
    ax.set_title(f"5-Fold Learning Curve — {best_name}"); ax.set_xlabel("Training Rows"); ax.set_ylabel("Macro F1 (%)"); ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "learning_curve.png"), dpi=140); plt.close()

    raw_ref = pd.read_csv(resolve_raw_file(base_dir))
    preset_cls = ["MQTT_Publish", "Thing_Speak", "DOS_SYN_Hping", "ARP_poisioning", "NMAP_XMAS_TREE_SCAN", "DDOS_Slowloris"]
    raw_85_samples = {c: raw_ref[raw_ref[TARGET_COL] == c].iloc[[0]].to_csv(index=False).strip() for c in preset_cls if not raw_ref[raw_ref[TARGET_COL] == c].empty}
    sample_presets = {c: {f: float(test_df[test_df[TARGET_COL] == c].iloc[0][f]) for f in features} for c in preset_cls if not test_df[test_df[TARGET_COL] == c].empty}

    joblib.dump({
        "model_name": best_name, "model": best_model, "features": features, "target_encoder": enc,
        "normal_classes": normal_classes, "class_weights_by_id": bundle.get("class_weights_by_id", {}),
        "class_weights_by_name": bundle.get("class_weights_by_name", {}),
        "metrics": {"accuracy": round(m_sum["accuracy"], 4), "micro_f1": round(m_sum["micro_f1"], 4),
                    "macro_f1": round(m_sum["macro_f1"], 4), "binary_accuracy": round(m_sum["binary_accuracy"], 4),
                    "test_rows": len(test_df), "train_rows": len(train_df), "cv_macro_f1": cv_mf1, "best_params": best_params},
        "sample_presets": sample_presets, "raw_columns_85": list(raw_ref.columns), "raw_85_samples": raw_85_samples,
    }, os.path.join(models_dir, "iot_ids_model.joblib"), compress=0)
    print(f"[PART 3 OK] Best: {best_name} | Acc={m_sum['accuracy']:.4f} | MacroF1={m_sum['macro_f1']:.4f} | BinAcc={m_sum['binary_accuracy']:.4f}")
