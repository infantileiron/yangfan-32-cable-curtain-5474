FABRICS = ("细绢", "仿麻", "短绒")
CONTINUOUS = ("span_cm", "cloth_g_m2", "edge_fold_cm")


def partition(rows):
    groups = {"训练": [], "留出": [], "待调": []}
    for row in rows:
        missing_trial = row["trial_tension_n"] is None and row["measured_drop_mm"] is None
        complete_trial = row["trial_tension_n"] is not None and row["measured_drop_mm"] is not None
        if not (missing_trial if row["split"] == "待调" else complete_trial):
            raise ValueError(f"{row['sample_id']} 的张力和垂量须成对写入历史行，待调行须双空。")
        if row["split"] == "待调" and (row["target_drop_mm"] is None or row["rack_limit_n"] is None):
            raise ValueError(f"{row['sample_id']} 的待调行需要目标垂量与台架上限。")
        groups[row["split"]].append(row)
    training, holdout, pending = groups.values()
    if len(training) < 36 or len(holdout) < 12 or not pending:
        raise ValueError("至少需要 36 条训练记录、12 条留出记录和 1 个待调标样。")
    return training, holdout, pending


def training_range(training, key):
    return min(row[key] for row in training), max(row[key] for row in training)
