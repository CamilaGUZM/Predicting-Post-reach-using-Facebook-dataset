"""One-time evaluation on the reserved November-December posts."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import mean_absolute_error
from statsmodels.stats.multitest import multipletests

from .config import FULL_SETS, TARGET
from .evaluation import scores
from .extensions import EXT_GRIDS
from .models import MAKERS, fit_predict
from .plotting import save_fig

BASELINE = ("Constant: median", "None")


def fit_final_models(exp, final_train):
    """Refit the fixed model choices on January-October and predict the test posts."""
    test = exp.test
    specs = [(m, i) for m in ["Ridge", "Random forest"] for i in ["Audience only"] + FULL_SETS] + \
            [(m, i) for m in EXT_GRIDS for i in FULL_SETS]
    preds = {BASELINE: np.full(len(test), final_train[TARGET].median())}
    for name, inputs in specs:
        params = exp.chosen[(name, inputs, "Log")]
        preds[(name, inputs)] = fit_predict(MAKERS[name], inputs, final_train, test, **params)
        print(f"{name:18s} | {inputs:15s} | {params}")

    print("\nTraining posts:", len(final_train), "| Test posts:", len(test))
    print("Median reach January-October:", final_train[TARGET].median())
    print("Test page likes:", test["Page total likes"].min(), "to", test["Page total likes"].max())
    return preds


def make_paired_test(test):
    """Return a function comparing the absolute errors of a model with those of a baseline."""
    y_test = test[TARGET]
    order = test.sort_values("Page total likes").index  # time order for the HAC standard error
    pos = test.index.get_indexer(order)
    rng = np.random.default_rng(2026)
    boot_idx = rng.integers(0, len(test), size=(5000, len(test)))

    def paired_vs(pred, base_err):
        d = np.abs(y_test.values - pred) - base_err
        dm = sm.OLS(d[pos], np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        w = stats.wilcoxon(d) if np.any(d != 0) else None
        boot = d[boot_idx].mean(axis=1)
        return {"MAE diff": d.mean(), "CI low": np.percentile(boot, 2.5), "CI high": np.percentile(boot, 97.5),
                "DM t": float(np.asarray(dm.tvalues)[0]), "DM p": float(np.asarray(dm.pvalues)[0]),
                "Wilcoxon p": np.nan if w is None else w.pvalue}

    return paired_vs


def plot_test_results(test, paired, final_results, preds):
    y_test = test[TARGET]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.1, 1]})
    lab = paired["Model"] + " | " + paired["Inputs"]
    fam_color = {"Ridge": "tab:blue", "Random forest": "tab:green", "Lasso": "tab:cyan", "Spline GAM": "tab:purple",
                 "Gradient boosting": "tab:olive", "Neural network": "tab:red"}
    y_pos = np.arange(len(paired))[::-1]
    axes[0].errorbar(paired["MAE diff"], y_pos,
                     xerr=[paired["MAE diff"] - paired["CI low"], paired["CI high"] - paired["MAE diff"]],
                     fmt="none", ecolor="grey", capsize=3)
    axes[0].scatter(paired["MAE diff"], y_pos, c=[fam_color[m] for m in paired["Model"]], zorder=3)
    axes[0].axvline(0, color="black", ls="--", lw=1)
    axes[0].set_yticks(y_pos, lab)
    axes[0].set(title="Test MAE minus constant-median MAE\n(bootstrap 95% CI; left of 0 = better)",
                xlabel="Difference in MAE (people reached)")

    best = final_results[final_results["Model"] != BASELINE[0]].iloc[0]
    pred = preds[(best["Model"], best["Inputs"])]
    colors = test["Type"].map({"Photo": "tab:blue", "Status": "tab:orange", "Link": "tab:green", "Video": "tab:red"})
    axes[1].scatter(y_test, pred, alpha=0.6, c=colors)
    axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "k--")
    axes[1].set(xscale="log", yscale="log", xlabel="Real reach (log scale)", ylabel="Predicted reach (log scale)",
                title=f"Test posts: {best['Model']}, {best['Inputs']}\n(blue photo, orange status, green link, red video)")
    plt.tight_layout()
    save_fig("fig21_test_results")

    errors = (y_test - pred).abs()
    print("Best model on the test posts:", best["Model"], "|", best["Inputs"])
    print("Share of total error from the 5 largest errors:", round(errors.nlargest(5).sum() / errors.sum(), 2))


def validation_vs_test(exp, final_train, final_results, test_median_mae):
    y_test = exp.test[TARGET]
    val = exp.table()
    val = val[(val["Target"] == "Log") | (val["Model"] == BASELINE[0])][["Model", "Inputs", "MAE"]]
    summary = final_results[["Model", "Inputs", "MAE", "R2", "Rank corr."]].merge(
        val, on=["Model", "Inputs"], suffixes=(" test", " validation"))
    summary["Validation vs median (%)"] = (summary["MAE validation"] / exp.median_mae() - 1) * 100
    summary["Test vs median (%)"] = (summary["MAE test"] / test_median_mae - 1) * 100
    print(summary.round(1), "\n")
    print("Spearman correlation between validation and test ranking of the models:",
          round(stats.spearmanr(summary["MAE validation"], summary["MAE test"]).correlation, 2), "\n")

    # stability check on the test posts, not used to choose anything
    for name in ["Random forest", "Gradient boosting", "Neural network"]:
        for inputs in FULL_SETS:
            maes = [mean_absolute_error(y_test, fit_predict(MAKERS[name], inputs, final_train, exp.test,
                                                            **{**exp.chosen[(name, inputs, "Log")], "seed": s}))
                    for s in range(5)]
            print(f"{name:17s} | {inputs:15s} | test MAE over 5 seeds: mean {np.mean(maes):,.0f} "
                  f"| lowest {min(maes):,.0f} | highest {max(maes):,.0f}")


def monthly_reach(model_data, final_train, y_test):
    ks = stats.ks_2samp(final_train[TARGET], y_test)
    mw = stats.mannwhitneyu(final_train[TARGET], y_test)
    print(f"Median reach Jan-Oct {final_train[TARGET].median():,.0f} vs Nov-Dec {y_test.median():,.0f}")
    print(f"KS D = {ks.statistic:.3f}, p = {ks.pvalue:.3f} | Mann-Whitney p = {mw.pvalue:.3f}")

    monthly = model_data.groupby("Post Month")[TARGET].agg(
        ["median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
    monthly.columns = ["median", "q25", "q75"]
    plt.figure(figsize=(8, 3.8))
    plt.fill_between(monthly.index, monthly["q25"], monthly["q75"], alpha=0.2, label="Interquartile range")
    plt.plot(monthly.index, monthly["median"], marker="o", label="Median")
    plt.axvspan(8.5, 10.5, color="orange", alpha=0.1, label="Validation")
    plt.axvspan(10.5, 12.5, color="red", alpha=0.1, label="Test")
    plt.xticks(range(1, 13))
    plt.xlabel("Month of 2014")
    plt.ylabel("People reached")
    plt.title("Monthly reach across the whole year (shown only after the final evaluation)")
    plt.legend(fontsize=8)
    save_fig("fig22_monthly_reach_all")


def run_final_evaluation(exp):
    test = exp.test
    y_test = test[TARGET]
    final_train = pd.concat([exp.train, exp.validation])
    preds = fit_final_models(exp, final_train)

    final_results = pd.DataFrame([{"Model": n, "Inputs": i, **scores(y_test, p)} for (n, i), p in preds.items()])
    test_median_mae = final_results.loc[final_results["Model"] == BASELINE[0], "MAE"].iloc[0]
    final_results["vs median (%)"] = (final_results["MAE"] / test_median_mae - 1) * 100
    final_results = final_results.sort_values("MAE").reset_index(drop=True)
    print("Median real reach in the test posts:", round(y_test.median()))
    print(final_results.round(3))

    paired_vs = make_paired_test(test)
    e_med = np.abs(y_test.values - preds[BASELINE])
    paired = pd.DataFrame([{"Model": n, "Inputs": i, **paired_vs(p, e_med)}
                           for (n, i), p in preds.items() if n != BASELINE[0]])
    paired["DM p (Holm)"] = multipletests(paired["DM p"], method="holm")[1]
    paired = paired.sort_values("MAE diff").reset_index(drop=True)
    print(paired.round(3))

    plot_test_results(test, paired, final_results, preds)

    rows = []
    for inputs in FULL_SETS:
        e_ridge = np.abs(y_test.values - preds[("Ridge", inputs)])
        for challenger in ["Random forest", "Gradient boosting", "Neural network", "Spline GAM"]:
            rows.append({"Comparison": f"{challenger} vs Ridge", "Inputs": inputs,
                         **paired_vs(preds[(challenger, inputs)], e_ridge)})
    print(pd.DataFrame(rows).round(3))

    validation_vs_test(exp, final_train, final_results, test_median_mae)
    monthly_reach(exp.model_data, final_train, y_test)
