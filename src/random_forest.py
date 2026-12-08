"""Random forest: first fit, tuning, diagnostics, importance and comparison."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score

from .config import FEATURE_SETS, FULL_SETS, TARGET
from .evaluation import show
from .linear_models import input_differences
from .models import fit_predict, make_forest
from .plotting import plot_pred_vs_real, save_fig

RF_GRID = [{"max_features": mf, "leaf": leaf} for mf in ["sqrt", 0.5, 1.0] for leaf in [1, 5, 10, 20]]


def first_fit(exp):
    train, validation, y_val = exp.train, exp.validation, exp.y_val
    print("Training page likes:  ", train["Page total likes"].min(), "to", train["Page total likes"].max())
    print("Validation page likes:", validation["Page total likes"].min(), "to", validation["Page total likes"].max())
    print("Share of validation posts at or above the training maximum:",
          (validation["Page total likes"] >= train["Page total likes"].max()).mean())

    for name in FULL_SETS:
        cols = FEATURE_SETS[name]
        model = make_forest(cols, True).fit(train[cols], train[TARGET])
        train_pred, pred = model.predict(train[cols]), model.predict(validation[cols])
        print(name, "| training MAE:", round(mean_absolute_error(train[TARGET], train_pred)),
              "| validation MAE:", round(mean_absolute_error(y_val, pred)),
              "| R2:", round(r2_score(y_val, pred), 2),
              "| rank corr.:", round(stats.spearmanr(pred, y_val).correlation, 2))


def tune_forest(exp):
    """Tune on every input set and both target scales; return the forest rows of the results."""
    grid = pd.concat([exp.tune("Random forest", RF_GRID, name, scale)
                      for name in FEATURE_SETS for scale in ["Original", "Log"]])
    rf = exp.table()
    rf = rf[rf["Model"] == "Random forest"]
    show(rf)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, name in zip(axes, FULL_SETS):
        tab = (grid[(grid["Inputs"] == name) & (grid["Target"] == "Log")]
               .assign(max_features=lambda d: d["max_features"].astype(str))
               .pivot(index="max_features", columns="leaf", values="MAE"))
        sns.heatmap(tab, annot=True, fmt=".0f", cmap="Blues", ax=ax, cbar=False)
        ax.set(title=f"Validation MAE, log target: {name}", xlabel="Minimum leaf size", ylabel="max_features")
    plt.tight_layout()
    save_fig("fig15_rf_tuning_grid")

    print(pd.DataFrame([exp.seed_check("Random forest", n) for n in FULL_SETS]).round(0))
    return rf


def compare_inputs(exp, rf):
    rf_table = rf.pivot_table(index="Inputs", columns="Target", values="MAE").loc[
        list(FEATURE_SETS), ["Original", "Log"]]
    rf_table["Change by logging"] = rf_table["Log"] - rf_table["Original"]
    print(rf_table.round(0))

    pred = fit_predict(make_forest, "Audience only", exp.train, exp.validation,
                       **exp.chosen[("Random forest", "Audience only", "Log")])
    print("\nDifferent forecasts made by the audience-only forest:", len(np.unique(pred.round())),
          "| value:", round(pred[0]))
    print(input_differences(rf_table[["Original", "Log"]]).round(0))


def best_forest(exp, rf):
    """Refit the best forest and report its errors."""
    train, validation, y_val = exp.train, exp.validation, exp.y_val
    best = rf.sort_values("MAE").iloc[0]
    inputs, scale = best["Inputs"], best["Target"]
    cols = FEATURE_SETS[inputs]
    print("Best random forest:", inputs, "|", scale, "|", best["Settings"])
    print("MAE:", round(best["MAE"]), "| R2:", round(best["R2"], 3), "| rank corr.:", round(best["Rank corr."], 3))

    model = make_forest(cols, scale == "Log", **exp.chosen[("Random forest", inputs, scale)])
    model.fit(train[cols], train[TARGET])
    pred = model.predict(validation[cols])

    plot_pred_vs_real(y_val, pred, "Random forest: predicted vs real reach (validation)", "fig16_rf_pred_vs_real")

    errors = (y_val - pred).abs()
    print("Median real reach in validation:", round(y_val.median()))
    print("Median absolute error:", round(errors.median()))
    print("Share of posts where the forecast is too high:", round((pred > y_val).mean(), 2))
    print("Share of total error from the 5 largest errors:", round(errors.nlargest(5).sum() / errors.sum(), 2))

    check = validation[["Type", "Category", "Post Month", TARGET]].copy()
    check["Predicted"] = pred
    check["Error"] = errors
    agg = dict(Posts=(TARGET, "count"), MAE=("Error", "mean"), Median_real=(TARGET, "median"),
               Median_predicted=("Predicted", "median"))
    print(check.groupby("Type").agg(**agg).round(0), "\n")
    print(check.groupby("Post Month").agg(**agg).round(0), "\n")
    print(check.sort_values("Error", ascending=False).head(5).round(0))
    return model, pred, cols, scale


def importance_plot(exp, model, pred, cols, scale):
    validation, y_val = exp.validation, exp.y_val
    pipe = model.regressor_ if scale == "Log" else model
    names = [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    used = pd.Series(pipe.named_steps["model"].feature_importances_, index=names)
    used = used.groupby(lambda c: next(v for v in cols if c.startswith(v))).sum()

    rng = np.random.default_rng(0)
    base_mae = mean_absolute_error(y_val, pred)
    rise, rise_std = {}, {}
    for col in cols:
        rises = []
        for _ in range(30):
            shuffled = validation.copy()
            shuffled[col] = rng.permutation(shuffled[col].values)
            rises.append(mean_absolute_error(y_val, model.predict(shuffled[cols])) - base_mae)
        rise[col], rise_std[col] = np.mean(rises), np.std(rises)

    importance = pd.DataFrame({"Used in training splits": used, "MAE rise when shuffled": pd.Series(rise),
                               "Std of rise": pd.Series(rise_std)}).sort_values("MAE rise when shuffled")
    print(importance.round(3))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    importance["Used in training splits"].plot(kind="barh", ax=axes[0], color="tab:grey")
    axes[0].set(title="Impurity importance (training splits)", xlabel="Share of split improvement")
    importance["MAE rise when shuffled"].plot(kind="barh", xerr=importance["Std of rise"], ax=axes[1],
                                              color="tab:green")
    axes[1].set(title="Permutation importance (validation)", xlabel="Increase in validation MAE (people)")
    plt.tight_layout()
    save_fig("fig17_rf_importance")


def compare_all_models(exp, rf_pred):
    """Compare with baseline and linear models. Returns the expanding-window table."""
    all_results = exp.table().sort_values("MAE").reset_index(drop=True)
    median_mae = exp.median_mae()
    log_table = all_results[all_results["Target"] == "Log"].pivot_table(index="Inputs", columns="Model", values="MAE")
    log_table = log_table.loc[list(FEATURE_SETS), ["OLS", "Ridge", "Random forest"]]
    log_table["Constant median"] = median_mae
    print(log_table.round(0))

    labels = all_results["Model"] + " | " + all_results["Inputs"] + " | " + all_results["Target"]
    colors = ["grey" if i == "None" else ("tab:green" if m == "Random forest" else "tab:blue")
              for m, i in zip(all_results["Model"], all_results["Inputs"])]
    plt.figure(figsize=(8, 9))
    plt.barh(labels[::-1], all_results["MAE"][::-1], color=colors[::-1])
    plt.axvline(median_mae, color="black", ls="--", lw=1)
    plt.xlabel("Validation MAE (people reached)")
    plt.title("Validation error of every model (green = random forest, dashed = median)")
    plt.tight_layout()
    save_fig("fig18_validation_mae_all")

    core_specs = {f"{'RF' if m == 'Random forest' else m} | {i}": (m, i)
                  for m in ["Ridge", "Random forest"] for i in FULL_SETS}
    monthly = exp.expanding_window(core_specs)
    print(monthly.round(0), "\n")
    print("Mean over the four months:")
    print(monthly.drop(columns="Posts").mean().round(0))

    ratio = exp.y_val / rf_pred
    print("Real reach / forecast (validation posts):")
    print(ratio.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2), "\n")
    groups = pd.qcut(rf_pred, 3, labels=["Lowest third", "Middle third", "Highest third"])
    print(exp.y_val.groupby(np.asarray(groups), observed=True).agg(["count", "median", "mean"]).round(0))
    return monthly


def run_random_forest(exp):
    first_fit(exp)
    rf = tune_forest(exp)
    compare_inputs(exp, rf)
    model, pred, cols, scale = best_forest(exp, rf)
    importance_plot(exp, model, pred, cols, scale)
    return compare_all_models(exp, pred)
