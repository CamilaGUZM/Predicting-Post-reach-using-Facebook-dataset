"""Metrics, validation-set tuning and stability checks."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score

from .config import TARGET
from .models import MAKERS, fit_predict


def scores(y_true, pred):
    y_true, pred = np.asarray(y_true, float), np.asarray(pred, float)
    rank = np.nan if np.std(pred) < 1e-9 else stats.spearmanr(pred, y_true).correlation
    return {"MAE": mean_absolute_error(y_true, pred), "R2": r2_score(y_true, pred), "Rank corr.": rank,
            "MAPE (%)": 100 * np.mean(np.abs(y_true - pred) / y_true)}


def show(table, cols=("Model", "Inputs", "Target", "Settings", "MAE", "R2", "Rank corr.")):
    print(table[list(cols)].round(3))


class Experiment:
    """Holds the data splits, validation results and the selected hyperparameters."""

    def __init__(self, model_data, train, validation, test):
        self.model_data = model_data
        self.train = train
        self.validation = validation
        self.test = test
        self.y_val = validation[TARGET]
        self.results = []  # one row per (model, inputs, target) on the validation posts
        self.chosen = {}   # selected hyperparameters per (model, inputs, target)

    def table(self):
        return pd.DataFrame(self.results)

    def evaluate(self, name, inputs, scale, pred, settings=None):
        self.results.append({"Model": name, "Inputs": inputs, "Target": scale, "Settings": settings,
                             **scores(self.y_val, pred)})

    def tune(self, name, grid, inputs, scale="Log", record=True):
        """Grid search on the validation months. Returns the full trace of validation MAEs."""
        make, log = MAKERS[name], scale == "Log"
        trace, best = [], None
        for params in grid:
            pred = fit_predict(make, inputs, self.train, self.validation, log=log, **params)
            mae = mean_absolute_error(self.y_val, pred)
            trace.append({**params, "Inputs": inputs, "Target": scale, "MAE": mae})
            if best is None or mae < best[1]:
                best = (params, mae, pred)
        self.chosen[(name, inputs, scale)] = best[0]
        if record:
            self.evaluate(name, inputs, scale, best[2],
                          settings=", ".join(f"{k}={v}" for k, v in best[0].items()) or None)
        return pd.DataFrame(trace)

    def median_mae(self):
        """Validation MAE of the constant-median baseline."""
        table = self.table()
        return table.loc[table["Model"] == "Constant: median", "MAE"].iloc[0]

    def seed_check(self, name, inputs, seeds=range(10), scale="Log"):
        maes = [mean_absolute_error(self.y_val, fit_predict(
                    MAKERS[name], inputs, self.train, self.validation, log=scale == "Log",
                    **{**self.chosen[(name, inputs, scale)], "seed": s}))
                for s in seeds]
        return {"Model": name, "Inputs": inputs, "Mean MAE": np.mean(maes), "Lowest": min(maes), "Highest": max(maes)}

    def expanding_window(self, specs, months=(7, 8, 9, 10)):
        """specs: {label: (model name, inputs)} using the settings chosen on validation."""
        rows = []
        for month in months:
            before = self.model_data[self.model_data["Post Month"] < month]
            this = self.model_data[self.model_data["Post Month"] == month]
            row = {"Month": month, "Posts": len(this),
                   "Constant median": mean_absolute_error(this[TARGET], np.full(len(this), before[TARGET].median()))}
            for label, (name, inputs) in specs.items():
                pred = fit_predict(MAKERS[name], inputs, before, this, **self.chosen[(name, inputs, "Log")])
                row[label] = mean_absolute_error(this[TARGET], pred)
            rows.append(row)
        return pd.DataFrame(rows).set_index("Month")
