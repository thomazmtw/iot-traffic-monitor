"""PART 1 (Member 1): setup, data cleaning, rare-class removal, DOS_SYN cap and class weighting."""
import os
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight


# ==============================================================================
# PART 1 (TEAM MEMBER 1): CONSTANTS, DATA CLEANING, RARE-CLASS DROP,
#                         DOS_SYN_Hping REDUCTION (10^5 -> 10^4) & WEIGHTING
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root (parent of src/)
INPUT_FEATURES = [
    "flow_pkts_payload.avg", "id.resp_p", "fwd_init_window_size",
    "flow_pkts_per_sec", "fwd_PSH_flag_count", "flow_duration",
]
TARGET_COL = "Attack_type"
NORMAL_CLASSES = ["Thing_Speak", "MQTT_Publish", "Wipro_bulb"]
EXCLUDED_CLASSES = ["Metasploit_Brute_Force_SSH", "NMAP_FIN_SCAN"]
DOS_SYN_CLASS, DOS_SYN_CAP = "DOS_SYN_Hping", 10_000


def resolve_raw_file(base_dir=BASE_DIR):
    """Locate RT_IOT2022.csv in the workspace or parent directory."""
    for p in (os.path.join(base_dir, "data", "raw", "RT_IOT2022.csv"), os.path.join(base_dir, "RT_IOT2022.csv"), os.path.join(os.path.dirname(base_dir), "RT_IOT2022.csv")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("RT_IOT2022.csv not found.")


def clean_and_balance_dataset(raw_df, dos_cap=DOS_SYN_CAP, random_state=42):
    """Clean raw flows, drop exact duplicates + 2 ultra-rare classes, cap DOS_SYN=10k & weight."""
    df = raw_df.copy()
    raw_rows = len(df)
    for col in [c for c in ("proto", "service", TARGET_COL) if c in df.columns]:
        df[col] = df[col].astype(str).str.strip()
    if "service" in df.columns:
        df["service"] = df["service"].replace("-", "unknown")
    raw_vc = df[TARGET_COL].value_counts()

    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna().reset_index(drop=True)
    after_dropna = len(df)

    df = df.drop_duplicates(subset=[c for c in df.columns if c != "Unnamed: 0"]).reset_index(drop=True)
    dedup_rows = len(df)

    # Drop ultra-rare ambiguous classes (<40 rows) for stable 10-class prediction
    df = df[~df[TARGET_COL].isin(EXCLUDED_CLASSES)].reset_index(drop=True)
    after_excl_rows, dedup_vc = len(df), df[TARGET_COL].value_counts()

    # Cap majority DOS_SYN_Hping at 10,000 (10^4); keep 100% of all other 9 classes
    dos_mask = df[TARGET_COL] == DOS_SYN_CLASS
    dos_df = df[dos_mask].sample(n=min(dos_cap, int(dos_mask.sum())), random_state=random_state)
    audit_84_df = pd.concat([dos_df, df[~dos_mask]], ignore_index=True).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    reduced_rows, reduced_vc = len(audit_84_df), audit_84_df[TARGET_COL].value_counts()

    classes_sorted = sorted(reduced_vc.index)
    w_arr = compute_class_weight("balanced", classes=np.array(classes_sorted), y=audit_84_df[TARGET_COL].values)
    w_map = dict(zip(classes_sorted, map(float, w_arr)))

    const_cols = [c for c in audit_84_df.columns if c not in ("Unnamed: 0", TARGET_COL) and audit_84_df[c].nunique(dropna=False) <= 1]
    drop_cols = [c for c in ["Unnamed: 0"] + const_cols if c in audit_84_df.columns]
    balanced_df = audit_84_df.drop(columns=drop_cols).copy()
    balanced_df["traffic_group"] = np.where(balanced_df[TARGET_COL].isin(NORMAL_CLASSES), "Normal", "Attack")
    balanced_df["is_attack"] = (balanced_df["traffic_group"] == "Attack").astype(int)
    balanced_df["class_weight"] = balanced_df[TARGET_COL].map(w_map).round(6)

    dist_df = pd.DataFrame([{
        "Attack_type": c,
        "traffic_group": "Normal" if c in NORMAL_CLASSES else "Attack",
        "raw_count": int(raw_vc.get(c, 0)), "raw_pct": round(raw_vc.get(c, 0) / raw_rows * 100, 2),
        "dedup_count": int(dedup_vc.get(c, 0)), "dedup_pct": round(dedup_vc.get(c, 0) / after_excl_rows * 100, 2),
        "balanced_count": int(reduced_vc.get(c, 0)), "balanced_pct": round(reduced_vc.get(c, 0) / reduced_rows * 100, 2),
        "collection_class_weight": round(w_map[c], 4),
    } for c in dedup_vc.index]).sort_values("balanced_count", ascending=False).reset_index(drop=True)

    stats = {
        "raw_rows": raw_rows, "after_dropna_rows": after_dropna, "dedup_rows": dedup_rows,
        "after_excl_rows": after_excl_rows, "excluded_rows": dedup_rows - after_excl_rows,
        "reduced_rows": reduced_rows, "dos_before": int(dedup_vc.get(DOS_SYN_CLASS, 0)),
        "dos_after": int(reduced_vc.get(DOS_SYN_CLASS, 0)), "dropped_cols": drop_cols,
    }
    return balanced_df, audit_84_df, dist_df, stats


def run_part1_clean(base_dir=BASE_DIR):
    """Run Part 1: Raw CSV -> cleaned, balanced 6-feature CSV + percentage summary."""
    raw_df = pd.read_csv(resolve_raw_file(base_dir))
    balanced_df, _, dist_df, stats = clean_and_balance_dataset(raw_df)
    out_file = os.path.join(base_dir, "data", "iot_clean_6features.csv")
    sum_file = os.path.join(base_dir, "outputs", "eda", "tables", "class_summary.csv")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    os.makedirs(os.path.dirname(sum_file), exist_ok=True)
    balanced_df[INPUT_FEATURES + [TARGET_COL, "class_weight"]].to_csv(out_file, index=False)
    dist_df.to_csv(sum_file, index=False)
    print(f"[PART 1 OK] {stats['raw_rows']:,} -> {stats['dedup_rows']:,} dedup -> {stats['after_excl_rows']:,} (10-class) -> {stats['reduced_rows']:,} balanced.")
