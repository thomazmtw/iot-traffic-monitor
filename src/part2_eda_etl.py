"""PART 2 (Member 2): 84-column MI and correlation audit, ablation, EDA plots, weighted split and ETL to SQLite."""
import os, sqlite3, time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

from part1_data_cleaning import (BASE_DIR, INPUT_FEATURES, NORMAL_CLASSES, TARGET_COL,
                                 clean_and_balance_dataset, resolve_raw_file)


# ==============================================================================
# PART 2 (TEAM MEMBER 2): 84-COL MI & CORRELATION PROOF, ABLATION, EDA PLOTS,
#                         WEIGHTED 80/20 SPLIT & FULL ETL -> SQLITE WAREHOUSE
# ==============================================================================
def analyze_all_84_columns(audit_84_df, random_state=42):
    """Audit all 84 non-target columns using Mutual Information and target correlations."""
    df_enc = audit_84_df.copy()
    cat_cols = [c for c in ("proto", "service") if c in df_enc.columns]
    for col in cat_cols:
        df_enc[col] = LabelEncoder().fit_transform(df_enc[col].astype(str))

    y_str = df_enc[TARGET_COL].astype(str)
    y_id = pd.Series(LabelEncoder().fit_transform(y_str), index=df_enc.index)
    y_bin = pd.Series((~y_str.isin(NORMAL_CLASSES)).astype(int), index=df_enc.index)
    y_dummies = pd.get_dummies(y_str, dtype=float)

    pred_cols = [c for c in df_enc.columns if c != TARGET_COL]
    X_all = df_enc[pred_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    disc_mask = [c in cat_cols for c in pred_cols]

    mi_12 = mutual_info_classif(X_all, y_id.values, discrete_features=disc_mask, random_state=random_state)
    mi_bin = mutual_info_classif(X_all, y_bin.values, discrete_features=disc_mask, random_state=random_state)
    corr_bin = X_all.apply(lambda s: s.corr(y_bin)).fillna(0.0)
    corr_tid = X_all.apply(lambda s: s.corr(y_id)).fillna(0.0)
    cls_corr = pd.DataFrame({c: X_all.apply(lambda s: s.corr(y_dummies[c])).fillna(0.0) for c in y_dummies.columns}, index=pred_cols).abs()
    corr_sel6 = X_all.corr().loc[pred_cols, INPUT_FEATURES].abs().fillna(0.0)

    rows = []
    for i, col in enumerate(pred_cols):
        nunq, is_sel = int(audit_84_df[col].nunique(dropna=False)), col in INPUT_FEATURES
        m_sel, c_sel = float(corr_sel6.loc[col].max()), str(corr_sel6.loc[col].idxmax())
        status = (
            "Dropped: Index Leakage" if col == "Unnamed: 0" else
            "Dropped: Constant Zero-Variance" if nunq <= 1 else
            "Selected (6 Key Predictors)" if is_sel else
            "Dropped: Categorical Text (proto/service)" if col in cat_cols else
            "Dropped: Ephemeral Source Port Leakage" if col == "id.orig_p" else
            f"Redundant with {c_sel} (|r|={m_sel:.2f})" if m_sel >= 0.70 else
            "Secondary / Sub-Cluster Feature"
        )
        rows.append({
            "column_name": col, "nunique": nunq,
            "mi_12class": round(float(mi_12[i]), 4), "mi_binary": round(float(mi_bin[i]), 4),
            "abs_corr_binary": round(float(abs(corr_bin[col])), 4),
            "abs_corr_target_id": round(float(abs(corr_tid[col])), 4),
            "max_class_abs_corr": round(float(cls_corr.loc[col].max()), 4),
            "top_correlated_class": str(cls_corr.loc[col].idxmax()),
            "max_corr_with_selected6": round(m_sel, 4), "closest_selected_feature": c_sel,
            "is_selected_6": is_sel, "selection_status": status,
        })
    tbl = pd.DataFrame(rows).sort_values("mi_12class", ascending=False).reset_index(drop=True)
    tbl["mi_rank"] = tbl.index + 1
    corr_order = tbl.sort_values("max_class_abs_corr", ascending=False).index
    tbl["corr_rank"] = [{idx: r + 1 for r, idx in enumerate(corr_order)}[i] for i in tbl.index]
    return tbl


def run_feature_ablation_proof(balanced_df, audit_table, random_state=42):
    """Prove Selected 6 beat Naive Top-6 MI and Naive Top-6 Target Correlation."""
    valid = audit_table[~audit_table["column_name"].isin(["Unnamed: 0", "bwd_URG_flag_count"])]
    top6_mi = valid.sort_values("mi_12class", ascending=False)["column_name"].head(6).tolist()
    top6_corr = valid.sort_values("max_class_abs_corr", ascending=False)["column_name"].head(6).tolist()

    df_enc = balanced_df.copy()
    for col in [c for c in ("proto", "service") if c in df_enc.columns]:
        df_enc[col] = LabelEncoder().fit_transform(df_enc[col].astype(str))
    all_cols = [c for c in df_enc.columns if c not in (TARGET_COL, "traffic_group", "is_attack", "class_weight")]

    le = LabelEncoder()
    y = le.fit_transform(df_enc[TARGET_COL].astype(str))
    idx_tr, idx_te = train_test_split(np.arange(len(df_enc)), test_size=0.20, stratify=y, random_state=random_state)
    sw_tr = compute_sample_weight("balanced", y[idx_tr])
    y_bin_true = [0 if c in NORMAL_CLASSES else 1 for c in le.inverse_transform(y[idx_te])]

    rows = []
    for label, cols in [
        ("Selected 6 (MI + Low-Redundancy)", INPUT_FEATURES),
        ("Naive Top-6 MI (Payload Cluster)", top6_mi),
        ("Naive Top-6 Target Correlation", top6_corr),
        (f"All {len(all_cols)} Clean Predictors", all_cols),
    ]:
        X_sub = df_enc[cols]
        max_r = float(X_sub.corr().abs().where(~np.eye(len(cols), dtype=bool)).max().max()) if len(cols) > 1 else 0.0
        t0 = time.perf_counter()
        clf = HistGradientBoostingClassifier(random_state=random_state).fit(X_sub.iloc[idx_tr], y[idx_tr], sample_weight=sw_tr)
        pred = clf.predict(X_sub.iloc[idx_te])
        p_bin = [0 if c in NORMAL_CLASSES else 1 for c in le.inverse_transform(pred)]
        rows.append({
            "Feature_Set": label, "Num_Features": len(cols), "Max_Pairwise_Corr": round(max_r, 4),
            "Accuracy": round(float(accuracy_score(y[idx_te], pred)), 4),
            "Macro_F1": round(float(f1_score(y[idx_te], pred, average="macro")), 4),
            "Binary_Accuracy": round(float(accuracy_score(y_bin_true, p_bin)), 4),
            "Train_Time_s": round(time.perf_counter() - t0, 2),
        })
    return pd.DataFrame(rows)


def generate_eda_tables_and_plots(balanced_df, dist_df, audit_table, ablation_df, weights_df, tables_dir, plots_dir, audit_84_df):
    """Export 6 EDA summary tables and 6 PNG visualizations."""
    os.makedirs(tables_dir, exist_ok=True); os.makedirs(plots_dir, exist_ok=True)
    dist_df.to_csv(os.path.join(tables_dir, "class_summary.csv"), index=False)
    balanced_df[INPUT_FEATURES].describe().T.round(4).reset_index().rename(columns={"index": "feature"}).to_csv(os.path.join(tables_dir, "feature_stats.csv"), index=False)
    audit_table.to_csv(os.path.join(tables_dir, "all_84_columns_mi_correlation.csv"), index=False)
    audit_table[audit_table["is_selected_6"]].to_csv(os.path.join(tables_dir, "selected_6_features_proof.csv"), index=False)
    weights_df.to_csv(os.path.join(tables_dir, "class_weights.csv"), index=False)
    ablation_df.to_csv(os.path.join(tables_dir, "feature_selection_ablation.csv"), index=False)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    po = dist_df.sort_values("dedup_count", ascending=True)
    colors = ["#2a9d8f" if g == "Normal" else "#e76f51" for g in po["traffic_group"]]
    for ax, col, xlim, ttl in zip(axes, ["dedup_pct", "balanced_pct"], [95, 42], [f"Before ({int(dist_df['dedup_count'].sum()):,})", f"After 10^4 Cap ({int(dist_df['balanced_count'].sum()):,})"]):
        ax.barh(po["Attack_type"], po[col], color=colors); ax.set_xlim(0, xlim); ax.set_title(ttl); ax.set_xlabel("% of Dataset")
    plt.tight_layout(); plt.savefig(os.path.join(plots_dir, "01_class_distribution.png"), dpi=140); plt.close()

    pv = balanced_df["id.resp_p"].value_counts().head(8)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(pv.index.astype(str)[::-1], pv.values[::-1], color="#264653"); ax.set_xscale("log"); ax.set_title("Top 8 Destination Ports")
    plt.tight_layout(); plt.savefig(os.path.join(plots_dir, "02_top_ports.png"), dpi=140); plt.close()

    plt.figure(figsize=(6.8, 5.2))
    sns.heatmap(balanced_df[INPUT_FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1)
    plt.title("6 Selected Features Correlation (Max |r| = 0.39)"); plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "03_feature_correlation.png"), dpi=140); plt.close()

    ca = audit_table[audit_table["column_name"] != "Unnamed: 0"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    for ax, metric, ttl in zip(axes, ["mi_12class", "max_class_abs_corr"], ["Top 20 Mutual Information", "Top 20 Target |r|"]):
        top20 = ca.sort_values(metric, ascending=False).head(20).iloc[::-1]
        ax.barh(top20["column_name"], top20[metric], color=["#0d9488" if s else "#94a3b8" for s in top20["is_selected_6"]]); ax.set_title(ttl)
    plt.tight_layout(); plt.savefig(os.path.join(plots_dir, "04_mi_and_target_correlation.png"), dpi=140); plt.close()

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for mask, color, label, sz in [
        (~audit_table["is_selected_6"] & (audit_table["column_name"] != "Unnamed: 0"), "#94a3b8", "Other 77 Features", 50),
        (audit_table["column_name"] == "Unnamed: 0", "#ef4444", "Unnamed: 0 (Leakage)", 120),
        (audit_table["is_selected_6"], "#0d9488", "Selected 6 Predictors", 140),
    ]:
        sub = audit_table[mask]; ax.scatter(sub["max_class_abs_corr"], sub["mi_12class"], c=color, s=sz, label=label)
    ax.set_xlabel("Max |r| vs Target Classes"); ax.set_ylabel("Mutual Information"); ax.set_title("84-Column Audit: MI vs Target Correlation"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(plots_dir, "05_all84_mi_vs_corr_proof.png"), dpi=140); plt.close()

    y_str = audit_84_df[TARGET_COL].astype(str); td = pd.get_dummies(y_str, dtype=float); td["is_attack"] = (~y_str.isin(NORMAL_CLASSES)).astype(float)
    cmp_cols = [c for c in INPUT_FEATURES + ["Unnamed: 0", "fwd_URG_flag_count", "bwd_URG_flag_count"] if c in audit_84_df.columns]
    df_cmp = audit_84_df[cmp_cols].apply(pd.to_numeric, errors="coerce")
    grid = pd.DataFrame({tc: df_cmp.apply(lambda s: s.corr(td[tc])).fillna(0.0) for tc in td.columns}, index=cmp_cols)
    plt.figure(figsize=(13.5, 6.2)); sns.heatmap(grid, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1)
    plt.title("Feature vs Target Class Correlation Heatmap"); plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "06_feature_vs_target_heatmap.png"), dpi=140); plt.close()


def prepare_weighted_splits(ml_df, test_size=0.20, random_state=42):
    """Stratified 80/20 split with balanced sample_weight computed strictly on train labels."""
    X, y = ml_df[INPUT_FEATURES].copy(), ml_df[TARGET_COL].astype(str).str.strip().copy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)

    enc = LabelEncoder()
    y_tr_id, y_te_id = enc.fit_transform(y_tr), enc.transform(y_te)
    cids = np.arange(len(enc.classes_))
    cw_vals = compute_class_weight("balanced", classes=cids, y=y_tr_id)
    cw_by_id = dict(zip(map(int, cids), map(float, cw_vals)))
    cw_by_name = dict(zip(map(str, enc.classes_), map(float, cw_vals)))

    train_df = X_tr.assign(target_id=y_tr_id, Attack_type=y_tr.values, sample_weight=np.round(compute_sample_weight("balanced", y_tr_id), 6))
    test_df = X_te.assign(target_id=y_te_id, Attack_type=y_te.values)

    tr_vc, te_vc = pd.Series(y_tr.values).value_counts(), pd.Series(y_te.values).value_counts()
    weights_df = pd.DataFrame([{
        "target_id": cid, "Attack_type": name, "traffic_group": "Normal" if name in NORMAL_CLASSES else "Attack",
        "train_count": int(tr_vc.get(name, 0)), "train_pct": round(tr_vc.get(name, 0) / len(train_df) * 100, 2),
        "test_count": int(te_vc.get(name, 0)), "test_pct": round(te_vc.get(name, 0) / len(test_df) * 100, 2),
        "balanced_weight": round(cw_by_id[cid], 4), "effective_train_weight": round(tr_vc.get(name, 0) * cw_by_id[cid], 2),
    } for cid, name in enumerate(enc.classes_)]).sort_values("train_count", ascending=False).reset_index(drop=True)

    return {"train_df": train_df, "test_df": test_df, "target_encoder": enc,
            "class_weights_by_id": cw_by_id, "class_weights_by_name": cw_by_name, "weights_df": weights_df}


def run_part2_etl(base_dir=BASE_DIR):
    """Run Part 2: Extract, 84-Col MI/Corr Audit, Ablation, Weighted Split & SQLite Load."""
    raw_df = pd.read_csv(resolve_raw_file(base_dir))
    balanced_df, audit_84_df, dist_df, stats = clean_and_balance_dataset(raw_df)
    audit_table = analyze_all_84_columns(audit_84_df)
    ablation_df = run_feature_ablation_proof(balanced_df, audit_table)

    ml_df = balanced_df[INPUT_FEATURES + [TARGET_COL, "class_weight"]].copy()
    prep = prepare_weighted_splits(ml_df)

    data_dir, ready_dir = os.path.join(base_dir, "data"), os.path.join(base_dir, "data", "ready")
    rep_dir = os.path.join(base_dir, "outputs", "etl_reports")
    eda_tdir, eda_pdir = os.path.join(base_dir, "outputs", "eda", "tables"), os.path.join(base_dir, "outputs", "eda", "plots")
    for d in (data_dir, ready_dir, rep_dir, eda_tdir, eda_pdir):
        os.makedirs(d, exist_ok=True)

    ml_df.to_csv(os.path.join(data_dir, "iot_clean_6features.csv"), index=False)
    prep["train_df"].to_csv(os.path.join(ready_dir, "train.csv"), index=False)
    prep["test_df"].to_csv(os.path.join(ready_dir, "test.csv"), index=False)
    joblib.dump({
        "features": INPUT_FEATURES, "target_encoder": prep["target_encoder"], "normal_classes": NORMAL_CLASSES,
        "class_weights_by_id": prep["class_weights_by_id"], "class_weights_by_name": prep["class_weights_by_name"],
    }, os.path.join(ready_dir, "encoders.joblib"))

    reports = {
        "attack_summary_report.csv": dist_df,
        "class_weights_report.csv": prep["weights_df"],
        "all_84_columns_mi_correlation.csv": audit_table,
        "feature_selection_ablation.csv": ablation_df,
        "top_targeted_ports_report.csv": (
            balanced_df.groupby("id.resp_p").agg(
                total_flows=(TARGET_COL, "size"), pct_of_flows=(TARGET_COL, lambda s: round(len(s) / len(balanced_df) * 100, 2)),
                attack_flows=("is_attack", "sum"), normal_flows=("is_attack", lambda s: int((s == 0).sum())),
                dominant_class=(TARGET_COL, lambda s: s.mode().iloc[0]),
            ).sort_values("total_flows", ascending=False).head(15).reset_index()
        ),
        "protocol_service_report.csv": (
            balanced_df.groupby(["proto", "service", "traffic_group"]).size().reset_index(name="flow_count")
            .assign(percentage=lambda d: (d["flow_count"] / len(balanced_df) * 100).round(2))
            .sort_values("flow_count", ascending=False).reset_index(drop=True)
        ),
        "feature_summary_report.csv": balanced_df[INPUT_FEATURES].describe().T.round(4).reset_index().rename(columns={"index": "feature"}),
        "transformation_log.csv": pd.DataFrame([
            {"step": "T1-T2 Clean & Dedup", "rows_before": stats["raw_rows"], "rows_after": stats["dedup_rows"]},
            {"step": "T2b Drop Rare Metasploit/FIN", "rows_before": stats["dedup_rows"], "rows_after": stats["after_excl_rows"]},
            {"step": "T3 DOS_SYN_Hping 10^5->10^4", "rows_before": stats["after_excl_rows"], "rows_after": stats["reduced_rows"]},
            {"step": "T7 Weighted 80/20 Split", "rows_before": len(ml_df), "rows_after": len(prep["train_df"])},
        ]),
    }
    for name, tbl in reports.items():
        tbl.to_csv(os.path.join(rep_dir, name), index=False)

    generate_eda_tables_and_plots(balanced_df, dist_df, audit_table, ablation_df, prep["weights_df"], eda_tdir, eda_pdir, audit_84_df)

    db_df = ml_df.assign(traffic_group=np.where(ml_df[TARGET_COL].isin(NORMAL_CLASSES), "Normal", "Attack"))
    with sqlite3.connect(os.path.join(data_dir, "traffic_monitor.db")) as conn:
        for tname, frame in [
            ("iot_clean_flows", db_df), ("attack_summary", dist_df), ("class_weights", prep["weights_df"]),
            ("feature_mi_correlation_84cols", audit_table), ("feature_selection_ablation", ablation_df),
            ("top_targeted_ports", reports["top_targeted_ports_report.csv"]), ("etl_transformation_log", reports["transformation_log.csv"]),
        ]:
            frame.to_sql(tname, conn, if_exists="replace", index=False)
    print(f"[PART 2 OK] ETL, 84-col audit, 6 EDA plots & SQLite saved ({stats['reduced_rows']:,} balanced flows).")
