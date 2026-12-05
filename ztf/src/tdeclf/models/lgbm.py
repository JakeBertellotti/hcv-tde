from __future__ import annotations

import lightgbm as lgb
import numpy as np

from . import pos_weight


class LGBMSpec:
    name = "lgbm"

    def suggest(self, trial) -> dict:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 63, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }

    def fit_predict(self, data, train_idx, test_idx, params, seed) -> np.ndarray:
        y_tr = data.y[train_idx]
        model = lgb.LGBMClassifier(
            **params,
            subsample_freq=1,
            scale_pos_weight=pos_weight(y_tr),  # class weighting
            random_state=seed,
            verbose=-1,
        )
        model.fit(data.X.iloc[train_idx], y_tr)  # LightGBM handles NaN natively
        return model.predict_proba(data.X.iloc[test_idx])[:, 1]
