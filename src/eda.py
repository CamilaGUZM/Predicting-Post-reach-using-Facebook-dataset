"""Exploratory analysis (training months only, except where inputs alone are shown)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .config import CAT_NAMES, TARGET
from .plotting import save_fig
from .stats_tests import chi2_by, group_test, kruskal_by


def period_shift(model_data, split):
    """Are the three periods comparable? (inputs only)"""
    shift_tests = pd.DataFrame(
        {v: chi2_by(v, model_data, split) for v in ["Type", "Category", "Paid", "Post Weekday"]} |
        {v: kruskal_by(v, model_data, split) for v in ["Post Hour", "Page total likes"]}).T
    order = ["Train", "Validation", "Test"]
    print(pd.crosstab(model_data["Type"], split, normalize="columns").round(3)[order])
    print(model_data.groupby(split)["Page total likes"].agg(["min", "max"]).loc[order])
    print(shift_tests)


def reach_distribution(train):
    print(train[["Page total likes", TARGET]].describe())

    plt.figure(figsize=(6.5, 4))
    sns.histplot(data=train, x=TARGET, bins=30)
    plt.title("Reach of training posts")
    plt.xlabel("People reached")
    plt.ylabel("Number of posts")
    save_fig("fig01_reach_histogram")

    log_reach = np.log(train[TARGET])
    shape = pd.DataFrame({
        "Skewness": [stats.skew(train[TARGET]), stats.skew(log_reach)],
        "Excess kurtosis": [stats.kurtosis(train[TARGET]), stats.kurtosis(log_reach)],
        "Shapiro-Wilk W": [stats.shapiro(train[TARGET])[0], stats.shapiro(log_reach)[0]],
        "Shapiro-Wilk p": [stats.shapiro(train[TARGET])[1], stats.shapiro(log_reach)[1]],
    }, index=["Reach", "log(Reach)"])
    print(shape.round(4))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    sns.histplot(log_reach, bins=30, kde=True, ax=axes[0])
    axes[0].set(title="log(reach), training posts", xlabel="log(people reached)", ylabel="Number of posts")
    stats.probplot(train[TARGET], dist="norm", plot=axes[1])
    axes[1].set(title="Normal Q–Q plot: reach")
    stats.probplot(log_reach, dist="norm", plot=axes[2])
    axes[2].set(title="Normal Q–Q plot: log(reach)")
    plt.tight_layout()
    save_fig("fig02_log_reach_qq")

    q1, q3 = log_reach.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flag = (log_reach < low) | (log_reach > high)
    print(f"Tukey fences on log reach: {np.exp(low):,.0f} to {np.exp(high):,.0f} people")
    print("Posts outside the fences:", int(flag.sum()), "of", len(train))
    print(train.loc[flag].sort_values(TARGET))


def formats(train):
    print(train.groupby("Type")[TARGET].agg(["count", "mean", "median"]))

    plt.figure(figsize=(6.5, 4))
    sns.boxplot(data=train, x="Type", y=TARGET, order=["Photo", "Status", "Link", "Video"])
    plt.yscale("log")
    plt.title("Reach by post format: training data")
    plt.ylabel("People reached (log scale)")
    save_fig("fig03_reach_by_type")

    kw_type, pairs_type = group_test(train, "Type")
    print(kw_type)
    print(pairs_type)


def content_and_promotion(train):
    print(train.groupby("Category")[TARGET].agg(["count", "mean", "median"]))
    print(train.groupby("Paid", dropna=False)[TARGET].agg(["count", "mean", "median"]))

    plot_df = train.assign(Content=train["Category"].map(CAT_NAMES),
                           Promotion=train["Paid"].map({0: "Not paid", 1: "Paid"}))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    sns.boxplot(data=plot_df, x="Content", y=TARGET, order=["Action", "Product", "Inspiration"], ax=axes[0])
    sns.boxplot(data=plot_df, x="Promotion", y=TARGET, order=["Not paid", "Paid"], ax=axes[1])
    for ax, t in zip(axes, ["Reach by content category", "Reach by paid promotion"]):
        ax.set_yscale("log")
        ax.set(title=t, xlabel="", ylabel="People reached (log scale)")
    plt.tight_layout()
    save_fig("fig04_reach_by_category_paid")

    kw_cat, pairs_cat = group_test(train, "Category")
    print("Category:", kw_cat)
    print(pairs_cat, "\n")

    paid_known = train.dropna(subset=["Paid"])
    a = paid_known.loc[paid_known["Paid"] == 1, TARGET]
    b = paid_known.loc[paid_known["Paid"] == 0, TARGET]
    u, p_paid = stats.mannwhitneyu(a, b, alternative="two-sided")
    print(f"Paid vs not paid: Mann-Whitney U = {u:.0f}, p = {p_paid:.3f}, "
          f"rank-biserial r = {1 - 2 * u / (len(a) * len(b)):.3f}")

    assoc = pd.DataFrame({
        f"{a} x {b}": chi2_by(a, data=train, by=train[b])
        for a, b in [("Type", "Paid"), ("Category", "Paid"), ("Type", "Category"), ("Category", "Post Weekday")]
    }).T.drop(columns="Test")
    print(pd.crosstab(train["Type"], train["Category"].map(CAT_NAMES)))
    print(assoc)


def publishing_times(train):
    hour_stats = train.groupby("Post Hour")[TARGET].agg(["count", "median"])
    print(hour_stats)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(hour_stats.index.astype(str), hour_stats["median"],
           color=["lightgrey" if c < 5 else "tab:blue" for c in hour_stats["count"]])
    for x, (c, m) in enumerate(zip(hour_stats["count"], hour_stats["median"])):
        ax.text(x, m, str(c), ha="center", va="bottom", fontsize=7)
    ax.set(title="Median reach by posting hour: training data (labels = number of posts; grey = fewer than 5)",
           xlabel="Posting hour", ylabel="Median people reached")
    save_fig("fig05_median_reach_by_hour")

    print(train.groupby("Post Weekday")[TARGET].agg(["count", "median"]))

    plt.figure(figsize=(6.5, 3.8))
    sns.boxplot(data=train, x="Post Weekday", y=TARGET, color="tab:blue")
    plt.yscale("log")
    plt.title("Reach by weekday code: training data")
    plt.xlabel("Weekday code (mapping to names not verified)")
    plt.ylabel("People reached (log scale)")
    save_fig("fig06_reach_by_weekday")

    blocks = pd.cut(train["Post Hour"], bins=[-1, 5, 11, 17, 23], labels=["00-05", "06-11", "12-17", "18-23"])
    with_blocks = train.assign(Block=blocks)
    kw_hour, _ = group_test(with_blocks, "Block")
    kw_week, _ = group_test(train, "Post Weekday")
    print("Hour blocks:", with_blocks.groupby("Block", observed=True)[TARGET].agg(["count", "median"]).T.to_dict())
    print(pd.DataFrame({"Hour block": kw_hour, "Weekday": kw_week}).T)


def audience_size(model_data, train, split):
    plt.figure(figsize=(6.5, 4))
    sns.scatterplot(data=train, x="Page total likes", y=TARGET, hue="Type", alpha=0.7)
    plt.yscale("log")
    plt.title("Page audience and post reach: training data")
    plt.xlabel("Page likes at publication")
    plt.ylabel("People reached (log scale)")
    save_fig("fig07_page_likes_vs_reach")

    pearson = stats.pearsonr(train["Page total likes"], train[TARGET])
    spearman = stats.spearmanr(train["Page total likes"], train[TARGET])
    print(f"Pearson r  = {pearson[0]:.4f} (p = {pearson[1]:.3f})")
    print(f"Spearman ρ = {spearman.correlation:.4f} (p = {spearman.pvalue:.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    sns.boxplot(data=model_data.assign(Period=split), x="Post Month", y="Page total likes", hue="Period",
                dodge=False, ax=axes[0])
    axes[0].axhline(train["Page total likes"].max(), color="black", ls="--", lw=1)
    axes[0].set(title="Page likes by month (inputs only, all posts)", xlabel="Month", ylabel="Page likes")
    monthly_train = train.groupby("Post Month")[TARGET].median()
    axes[1].plot(monthly_train.index, monthly_train.values, marker="o")
    axes[1].set(title="Median reach by month: training data", xlabel="Month", ylabel="Median people reached")
    plt.tight_layout()
    save_fig("fig08_page_likes_over_time")


def multivariate(df, train):
    short = {
        "Page total likes": "Page likes", "Category": "Category", "Post Month": "Month",
        "Post Weekday": "Weekday", "Post Hour": "Hour", "Paid": "Paid",
        "Lifetime Post Total Reach": "REACH", "Lifetime Post Total Impressions": "Impressions",
        "Lifetime Engaged Users": "Engaged users", "Lifetime Post Consumers": "Consumers",
        "Lifetime Post Consumptions": "Consumptions",
        "Lifetime Post Impressions by people who have liked your Page": "Fan impressions",
        "Lifetime Post reach by people who like your Page": "Fan reach",
        "Lifetime People who have liked your Page and engaged with your post": "Fan engaged",
        "comment": "Comments", "like": "Likes", "share": "Shares", "Total Interactions": "Interactions",
    }
    train_all = df.loc[train.index].rename(columns=short).drop(columns="Type")
    corr_all = train_all.corr(method="spearman")
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_all, cmap="RdBu_r", vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 6.5},
                square=True, cbar_kws={"shrink": 0.7})
    plt.title("Spearman correlations, training posts (REACH = target)")
    save_fig("fig09_correlation_all_attributes")
    print(corr_all["REACH"].drop("REACH").sort_values(ascending=False).round(3))

    # correlation between encoded inputs, and variance inflation factors
    design = pd.get_dummies(train[["Page total likes", "Post Hour", "Type", "Category", "Post Weekday", "Paid"]]
                            .assign(Paid=train["Paid"].fillna(train["Paid"].mode()[0])),
                            columns=["Type", "Category", "Post Weekday"], drop_first=True, dtype=float)
    design = design.rename(
        columns=lambda c: c.replace("Post Weekday", "Weekday").replace("Page total likes", "Page likes"))
    plt.figure(figsize=(9, 7.5))
    sns.heatmap(design.corr(), cmap="RdBu_r", vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 6.5},
                square=True, cbar_kws={"shrink": 0.7})
    plt.title("Correlation between encoded model inputs (training posts)")
    save_fig("fig10_correlation_inputs")

    X_vif = sm.add_constant(design)
    vif = pd.Series([variance_inflation_factor(X_vif.values, i) for i in range(1, X_vif.shape[1])],
                    index=design.columns, name="VIF").sort_values(ascending=False)
    print(vif.round(2))

    # pair plot
    pair_df = train.assign(**{"log(reach)": np.log(train[TARGET]),
                              "Content": train["Category"].map(CAT_NAMES)})[
        ["Page total likes", "Post Hour", "Post Weekday", "log(reach)", "Content"]]
    g = sns.pairplot(pair_df, hue="Content", hue_order=["Action", "Product", "Inspiration"],
                     plot_kws={"alpha": 0.6, "s": 18}, diag_kind="kde", height=2.1)
    g.figure.suptitle("Pair plot of numeric inputs and log reach (training posts)", y=1.02)
    save_fig("fig11_pairplot")

    # two-way summaries
    tw = train.assign(Content=train["Category"].map(CAT_NAMES))
    for title, index, columns in [("content and promotion", "Content", "Paid"),
                                  ("format and content", "Type", "Content")]:
        med = tw.pivot_table(index=index, columns=columns, values=TARGET, aggfunc="median")
        cnt = tw.pivot_table(index=index, columns=columns, values=TARGET, aggfunc="count")
        print(f"Median reach by {title} (count in brackets):")
        print(med.round(0).fillna(0).astype(int).astype(str) + " (" + cnt.fillna(0).astype(int).astype(str) + ")")


def run_eda(df, model_data, train, split):
    period_shift(model_data, split)
    reach_distribution(train)
    formats(train)
    content_and_promotion(train)
    publishing_times(train)
    audience_size(model_data, train, split)
    multivariate(df, train)
