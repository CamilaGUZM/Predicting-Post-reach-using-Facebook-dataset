"""Preprocessing pipeline and one 'maker' function per model family."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from .config import CATEGORICAL, FEATURE_SETS, NUMERIC, TARGET


class TrainScaler(BaseEstimator, TransformerMixin):
    """Standardise with the training mean and sample standard deviation (ddof=1)."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mean_, self.std_ = X.mean(axis=0), X.std(axis=0, ddof=1)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def make_preprocessor(cols, hour="linear", n_knots=7):
    """Imputation, one-hot encoding and scaling, learned from the fitting data only.
    hour="spline" replaces the linear hour term by a periodic cubic spline over 0-24h."""
    num = [c for c in NUMERIC if c in cols and not (hour == "spline" and c == "Post Hour")]
    cats = [c for c in CATEGORICAL if c in cols]
    steps = []
    if num:
        steps.append(("num", TrainScaler(), num))
    if hour == "spline" and "Post Hour" in cols:
        knots = np.linspace(0, 24, n_knots).reshape(-1, 1)
        steps.append(("hour", SplineTransformer(degree=3, knots=knots, extrapolation="periodic"), ["Post Hour"]))
    if cats:
        steps.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cats))
    return ColumnTransformer(steps)


def build_model(estimator, cols, log=True, **prep):
    """Preprocessing + estimator, optionally fitted on log reach and back-transformed with exp."""
    pipe = Pipeline([("prep", make_preprocessor(cols, **prep)), ("model", estimator)])
    if log:
        return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp, check_inverse=False)
    return pipe


# one maker per model family: (input columns, log target?, hyperparameters) -> unfitted model
def make_ols(cols, log):
    return build_model(LinearRegression(), cols, log)


def make_ridge(cols, log, alpha):
    return build_model(Ridge(alpha=alpha), cols, log)


def make_forest(cols, log, max_features="sqrt", leaf=1, seed=42):
    return build_model(RandomForestRegressor(n_estimators=500, max_features=max_features, min_samples_leaf=leaf,
                                             random_state=seed, n_jobs=-1), cols, log)


def make_lasso(cols, log, alpha):
    return build_model(Lasso(alpha=alpha, max_iter=100_000), cols, log)


def make_gam(cols, log, alpha, n_knots):
    return build_model(Ridge(alpha=alpha), cols, log, hour="spline", n_knots=n_knots)


def make_gbm(cols, log, learning_rate, max_depth, n_estimators, seed=42):
    return build_model(GradientBoostingRegressor(learning_rate=learning_rate, max_depth=max_depth,
                                                 n_estimators=n_estimators, subsample=0.8,
                                                 random_state=seed), cols, log)


def make_mlp(cols, log, hidden, alpha, seed=42):
    return build_model(MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, solver="lbfgs",
                                    max_iter=5000, random_state=seed), cols, log)


MAKERS = {"OLS": make_ols, "Ridge": make_ridge, "Random forest": make_forest, "Lasso": make_lasso,
          "Spline GAM": make_gam, "Gradient boosting": make_gbm, "Neural network": make_mlp}


def fit_predict(make, inputs, fit_df, pred_df, log=True, **params):
    """Fit a model on fit_df and predict reach (in people) for pred_df."""
    cols = FEATURE_SETS[inputs]
    return make(cols, log, **params).fit(fit_df[cols], fit_df[TARGET]).predict(pred_df[cols])
