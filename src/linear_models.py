"""Constant baseline, linear regression and Ridge."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FEATURE_SETS, TARGET
from .evaluation import show
from .models import MAKERS, fit_predict
from .plotting import plot_pred_vs_real, save_fig

RIDGE_GRID = [{"alpha": a} for a in [0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]]


def input_differences(table):
    """Change in validation MAE when inputs are added."""
    return pd.DataFrame({
        "Add Paid to audience only": table.loc["Audience + Paid"] - table.loc["Audience only"],
        "Add content/timing (no Paid)": table.loc["Full, no Paid"] - table.loc["Audience only"],
        "Add Paid to full inputs": table.loc["Full, with Paid"] - table.loc["Full, no Paid"],
    }).T


def run_linear_models(exp):
    train, validation, y_val = exp.train, exp.validation, exp.y_val
    print("Training posts:", len(train), "| Validation posts:", len(validation))

    # constant baselines
    exp.evaluate("Constant: mean", "None", "Original", np.full(len(validation), train[TARGET].mean()))
    exp.evaluate("Constant: median", "None", "Original", np.full(len(validation), train[TARGET].median()))
    show(exp.table())

    # original target
    for name in FEATURE_SETS:
        exp.tune("OLS", [{}], name, scale="Original")
    show(exp.table())
    for name in FEATURE_SETS:
        exp.tune("Ridge", RIDGE_GRID, name, scale="Original")
    show(exp.table())

    orig = exp.table()
    orig = orig[(orig["Target"] == "Original") & (orig["Inputs"] != "None")]
    mae_table = orig.pivot_table(index="Inputs", columns="Model", values="MAE").loc[list(FEATURE_SETS)]
    print(mae_table.round(0))
    print(input_differences(mae_table).round(0))

    # log target
    for name in FEATURE_SETS:
        exp.tune("OLS", [{}], name, scale="Log")
        exp.tune("Ridge", RIDGE_GRID, name, scale="Log")

    all_results = exp.table()
    compare = all_results[all_results["Inputs"] != "None"].pivot_table(
        index=["Inputs", "Model"], columns="Target", values="MAE")
    compare["Change by logging"] = compare["Log"] - compare["Original"]
    print(compare.round(0))

    all_results = exp.table().sort_values("MAE").reset_index(drop=True)
    show(all_results)

    labels = all_results["Model"] + " | " + all_results["Inputs"] + " | " + all_results["Target"]
    colors = ["grey" if i == "None" else "tab:blue" for i in all_results["Inputs"]]
    plt.figure(figsize=(8, 6.5))
    plt.barh(labels[::-1], all_results["MAE"][::-1], color=colors[::-1])
    plt.axvline(exp.median_mae(), color="black", ls="--", lw=1)
    plt.xlabel("Validation MAE (people reached)")
    plt.title("Validation error of the baseline and linear models (dashed = constant median)")
    plt.tight_layout()
    save_fig("fig13_validation_mae_linear")

    # best regression model
    best = all_results[all_results["Inputs"] != "None"].iloc[0]
    pred = fit_predict(MAKERS[best["Model"]], best["Inputs"], train, validation, log=best["Target"] == "Log",
                       **exp.chosen[(best["Model"], best["Inputs"], best["Target"])])
    print("Best regression model:", best["Model"], "|", best["Inputs"], "|", best["Target"])
    plot_pred_vs_real(y_val, pred, f"Predicted vs real reach: {best['Model']}, {best['Inputs']}",
                      "fig14_ridge_pred_vs_real")

    errors = (y_val - pred).abs()
    print("Median real reach in validation:", round(y_val.median()))
    print("Share of total error from the 5 largest errors:", round(errors.nlargest(5).sum() / errors.sum(), 2))
