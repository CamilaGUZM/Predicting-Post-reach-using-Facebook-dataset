"""Reusable statistical tests."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .config import TARGET


def chi2_by(var, data, by):
    """Chi-square test of independence and Cramér's V."""
    tab = pd.crosstab(data[var], by)
    chi2, p, dof, expected = stats.chi2_contingency(tab)
    v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
    return {"Test": "Chi-square", "Statistic": chi2, "df": dof, "p-value": p,
            "Effect size": v, "Min expected count": expected.min()}


def kruskal_by(var, data, by):
    """Kruskal-Wallis test and epsilon-squared effect size."""
    groups = [g[var].dropna().values for _, g in data.groupby(by)]
    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    return {"Test": "Kruskal-Wallis", "Statistic": h, "df": len(groups) - 1, "p-value": p,
            "Effect size": h / (n - 1), "Min expected count": np.nan}


def group_test(data, group, y=TARGET, min_n=1):
    """Kruskal-Wallis across groups plus pairwise Mann-Whitney tests with Holm correction."""
    d = data.dropna(subset=[group])
    groups = {k: g[y].values for k, g in d.groupby(group) if len(g) >= min_n}
    h, p = stats.kruskal(*groups.values())
    n = sum(len(v) for v in groups.values())
    overall = {"Groups": len(groups), "n": n, "H": round(h, 2), "p-value": p, "epsilon^2": round(h / (n - 1), 3)}
    pairs = []
    keys = list(groups)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = groups[keys[i]], groups[keys[j]]
            u, pu = stats.mannwhitneyu(a, b, alternative="two-sided")
            pairs.append({"Pair": f"{keys[i]} vs {keys[j]}", "n": f"{len(a)} / {len(b)}",
                          "Rank-biserial r": 1 - 2 * u / (len(a) * len(b)), "p": pu})
    pairs = pd.DataFrame(pairs)
    pairs["p (Holm)"] = multipletests(pairs["p"], method="holm")[1]
    return overall, pairs.round(4)
