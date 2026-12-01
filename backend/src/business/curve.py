import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .observations import CONTINUOUS, FABRICS, training_range


def observation_features(row, tension):
    return [tension, *(row[field] for field in CONTINUOUS), *(row["fabric"] == level for level in FABRICS)]


class DropCurve:
    def __init__(self, training):
        self.bounds = {key: training_range(training, key) for key in ("trial_tension_n", *CONTINUOUS)}
        self.supported_fabrics = {row["fabric"] for row in training}
        self.tension_min, self.tension_max = self.bounds["trial_tension_n"]
        if len({row["trial_tension_n"] for row in training}) < 8 or self.tension_max - self.tension_min < 8:
            raise ValueError("训练集须覆盖 8 个以上张力点，张力跨度至少 8 N。")
        x = [observation_features(row, row["trial_tension_n"]) for row in training]
        y = [row["measured_drop_mm"] for row in training]
        design = ColumnTransformer(
            [("curve", SplineTransformer(n_knots=6, degree=3, knots="uniform", include_bias=False), [0])],
            remainder="passthrough",
        )
        self.model = make_pipeline(design, StandardScaler(), Ridge(alpha=0.15)).fit(x, y)
        self.baseline = make_pipeline(StandardScaler(), Ridge(alpha=0.15)).fit(x, y)

    def uncovered(self, row):
        labels = {"span_cm": "跨度", "cloth_g_m2": "布重", "edge_fold_cm": "卷边尺寸"}
        outside = [
            label for key, label in labels.items() if not self.bounds[key][0] <= row[key] <= self.bounds[key][1]
        ]
        if row["fabric"] not in self.supported_fabrics:
            outside.append("布种")
        return "、".join(outside)

    def predict(self, row, tensions):
        return self.model.predict([observation_features(row, float(tension)) for tension in tensions])

    def evaluate(self, holdout):
        supported = [
            row for row in holdout if not self.uncovered(row)
            and self.tension_min <= row["trial_tension_n"] <= self.tension_max
        ]
        if len(supported) < 12:
            raise ValueError("留出集中至少需要 12 条落在训练覆盖范围内的记录。")
        x = [observation_features(row, row["trial_tension_n"]) for row in supported]
        y = np.asarray([row["measured_drop_mm"] for row in supported])
        errors = np.abs(y - self.model.predict(x))
        margin = float(np.quantile(errors, 0.9, method="higher"))
        return [
            {"label": "线性基线留出 MAE（mm）", "value": round(mean_absolute_error(y, self.baseline.predict(x)), 3)},
            {"label": "样条模型留出 MAE（mm）", "value": round(float(np.mean(errors)), 3)},
            {"label": "留出误差 P90（mm）", "value": round(margin, 3)},
            {"label": "纳入留出的标样", "value": len(supported)},
        ], margin
