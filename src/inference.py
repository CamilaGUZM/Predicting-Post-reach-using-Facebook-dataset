"""Inferential OLS regression on log reach, Wald tests and residual diagnostics."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from .config import TARGET
from .plotting import save_fig


def wald(model, prefixes):
    """Joint robust Wald test that every coefficient whose name starts with one of the prefixes is zero."""
    names = [n for n in model.params.index if n.startswith(tuple(prefixes))]
    R = np.zeros((len(names), len(model.params)))
    for i, n in enumerate(names):
        R[i, model.params.index.get_loc(n)] = 1
    w = model.wald_test(R, scalar=True, use_f=True)
    return {"Restrictions": len(names), "F": float(w.statistic), "p-value": float(w.pvalue)}


def run_inference(train):
    reg = train.dropna(subset=["Paid"]).rename(columns={"Page total likes": "likes", "Post Hour": "hour",
                                                        "Post Weekday": "weekday", TARGET: "reach"})
    reg["likes"] = reg["likes"] / 1000
    reg["log_reach"] = np.log(reg["reach"])
    f_audience = "log_reach ~ likes"
    f_full = "log_reach ~ likes + C(Type, Treatment('Photo')) + C(Category) + C(weekday) + hour"
    f_paid = f_full + " + Paid"
    ols = {name: smf.ols(f, data=reg).fit(cov_type="HC3")
           for name, f in [("Audience only", f_audience), ("Full, no Paid", f_full), ("Full, with Paid", f_paid)]}
    m = ols["Full, with Paid"]
    print(m.summary(slim=True))

    wald_table = pd.DataFrame({
        "H1: content + timing (all)": wald(m, ["C(Type", "C(Category", "C(weekday", "hour"]),
        "Format (Type)": wald(m, ["C(Type"]),
        "Content category": wald(m, ["C(Category"]),
        "Weekday": wald(m, ["C(weekday"]),
        "Hour (linear)": wald(m, ["hour"]),
        "H2: Paid": wald(m, ["Paid"]),
        "Page likes": wald(m, ["likes"]),
    }).T
    print("Adjusted R²:", {k: round(v.rsquared_adj, 3) for k, v in ols.items()})
    print(wald_table.round(4))

    # diagnostics: same model with the classical covariance
    m_plain = smf.ols(f_paid, data=reg).fit()
    resid = m_plain.resid
    bp_lm, bp_p, _, _ = het_breuschpagan(resid, m_plain.model.exog)
    jb, jb_p, skew_r, kurt_r = jarque_bera(resid)
    reset = linear_reset(m_plain, power=3, use_f=True)
    dw = durbin_watson(resid.loc[reg.sort_values(["likes", "hour"]).index])
    diag = pd.DataFrame({
        "Statistic": [bp_lm, jb, float(reset.fvalue), dw],
        "p-value": [bp_p, jb_p, float(reset.pvalue), np.nan]},
        index=["Breusch-Pagan LM", "Jarque-Bera", "RESET F (powers 2-3)", "Durbin-Watson (time order)"])
    print(f"Residual skewness {skew_r:.2f}, kurtosis {kurt_r:.2f}")
    cooks = m_plain.get_influence().cooks_distance[0]
    print("Posts with Cook's distance > 4/n:", int((cooks > 4 / len(reg)).sum()), "| max:", round(cooks.max(), 3))
    print(diag.round(4))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].scatter(m_plain.fittedvalues, resid, alpha=0.6, s=14)
    axes[0].axhline(0, color="black", lw=1)
    axes[0].set(title="Residuals vs fitted", xlabel="Fitted log(reach)", ylabel="Residual")
    stats.probplot(resid, dist="norm", plot=axes[1])
    axes[1].set(title="Normal Q–Q plot of residuals")
    axes[2].stem(np.arange(len(cooks)), cooks, markerfmt=" ", basefmt=" ")
    axes[2].axhline(4 / len(reg), color="red", ls="--", lw=1)
    axes[2].set(title="Cook's distance", xlabel="Post (training order)", ylabel="Cook's D")
    plt.tight_layout()
    save_fig("fig12_ols_diagnostics")
