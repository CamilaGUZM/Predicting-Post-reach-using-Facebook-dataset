"""Extension models: Lasso, spline GAM, gradient boosting and a neural network."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import FEATURE_SETS, FULL_SETS, TARGET
from .evaluation import show
from .models import make_lasso
from .plotting import save_fig

EXT_GRIDS = {
    "Lasso": [{"alpha": a} for a in [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]],
    "Spline GAM": [{"alpha": a, "n_knots": k} for k in [5, 7, 9] for a in [0.1, 1, 10, 100]],
    "Gradient boosting": [{"learning_rate": lr, "max_depth": d, "n_estimators": n}
                          for lr in [0.01, 0.05, 0.1] for d in [1, 2, 3] for n in [100, 300]],
    "Neural network": [{"hidden": h, "alpha": a} for h in [(4,), (8,), (16,), (16, 8)] for a in [0.1, 1, 10, 100]],
}


def plot_tuning(traces, median_mae):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.3))
    for inp, d in traces["Lasso"].groupby("Inputs"):
        axes[0].plot(d["alpha"], d["MAE"], marker="o", label=inp)
    axes[0].set(xscale="log", title="Lasso", xlabel="alpha", ylabel="Validation MAE")
    for (inp, k), d in traces["Spline GAM"].groupby(["Inputs", "n_knots"]):
        axes[1].plot(d["alpha"], d["MAE"], marker="o", ls="-" if "no" in inp else "--", label=f"{k} knots, {inp[6:]}")
    axes[1].set(xscale="log", title="Periodic-spline GAM", xlabel="alpha")
    t = traces["Gradient boosting"][lambda d: d["Inputs"] == "Full, no Paid"]
    for (lr, depth), d in t.groupby(["learning_rate", "max_depth"]):
        axes[2].plot(d["n_estimators"], d["MAE"], marker="o", label=f"lr={lr}, depth={depth}")
    axes[2].set(title="Gradient boosting (no Paid)", xlabel="Number of trees")
    t = traces["Neural network"][lambda d: d["Inputs"] == "Full, no Paid"]
    for h, d in t.groupby(t["hidden"].astype(str)):
        axes[3].plot(d["alpha"], d["MAE"], marker="o", label=f"hidden={h}")
    axes[3].set(xscale="log", yscale="log", title="Neural network (no Paid, log axis)", xlabel="Weight decay alpha")
    for ax in axes:
        ax.axhline(median_mae, color="black", ls=":", lw=1)
        ax.legend(fontsize=6)
    plt.tight_layout()
    save_fig("fig19_extension_tuning")


def lasso_coefficients(exp):
    inputs = "Full, with Paid"
    cols = FEATURE_SETS[inputs]
    params = exp.chosen[("Lasso", inputs, "Log")]
    model = make_lasso(cols, True, **params).fit(exp.train[cols], exp.train[TARGET])
    names = [n.split("__", 1)[1] for n in model.regressor_.named_steps["prep"].get_feature_names_out()]
    coef = pd.Series(model.regressor_.named_steps["model"].coef_, index=names)
    print("Lasso alpha:", params["alpha"], "| non-zero coefficients:", int((coef != 0).sum()), "of", len(coef))
    print(coef[coef != 0].sort_values().round(3))


def run_extensions(exp, monthly):
    traces = {name: pd.concat([exp.tune(name, grid, inputs) for inputs in FULL_SETS])
              for name, grid in EXT_GRIDS.items()}
    ext = exp.table()
    show(ext[ext["Model"].isin(EXT_GRIDS)])

    plot_tuning(traces, exp.median_mae())
    lasso_coefficients(exp)

    seed_table = pd.DataFrame([exp.seed_check(m, i) for m in ["Gradient boosting", "Neural network"]
                               for i in FULL_SETS])
    ext_monthly = exp.expanding_window({f"{m} | {i}": (m, i) for m in EXT_GRIDS for i in FULL_SETS})
    print(seed_table.round(0), "\n")
    print("Expanding-window MAE, mean over July-October:")
    ext_only = ext_monthly.drop(columns=["Posts", "Constant median"])
    print(pd.concat([monthly.drop(columns="Posts").mean(), ext_only.mean()]).sort_values().round(0))

    mw = pd.concat([monthly, ext_only], axis=1)
    rel = mw.drop(columns="Posts").div(mw["Constant median"], axis=0).sub(1).mul(100).drop(columns="Constant median")
    plt.figure(figsize=(9, 4.5))
    sns.heatmap(rel.T, annot=True, fmt=".0f", cmap="RdBu_r", center=0, cbar_kws={"label": "% MAE vs constant median"})
    plt.title("Expanding-window check: MAE relative to the constant median (negative = better)")
    plt.xlabel("Month forecast from all earlier months")
    plt.ylabel("")
    save_fig("fig20_expanding_window")
