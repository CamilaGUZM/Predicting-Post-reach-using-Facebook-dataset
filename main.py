"""Predicting Facebook reach for a cosmetics brand: runs the whole analysis.

Input : data/dataset_Facebook.csv
Output: figures/ (fig01-fig22 as PNG and PDF), data/train.csv, validation.csv, test_reserved.csv

Run   : python main.py
"""
import warnings

import pandas as pd

from src.data import check_data, load_data, save_splits, split_by_month
from src.eda import run_eda
from src.evaluation import Experiment
from src.extensions import run_extensions
from src.final_evaluation import run_final_evaluation
from src.inference import run_inference
from src.linear_models import run_linear_models
from src.plotting import setup_style
from src.random_forest import run_random_forest


def section(title):
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}", flush=True)


def main():
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 30)
    setup_style()

    section("1. Load and check the data")
    df = load_data()
    check_data(df)
    model_data, train, validation, test, split = split_by_month(df)

    section("2. Exploratory analysis")
    run_eda(df, model_data, train, split)

    section("3. Inferential regression")
    run_inference(train)
    save_splits(train, validation, test)

    exp = Experiment(model_data, train, validation, test)

    section("4. Baseline, linear regression and Ridge")
    run_linear_models(exp)

    section("5. Random forest")
    monthly = run_random_forest(exp)

    section("6. Extension models")
    run_extensions(exp, monthly)

    section("7. Final evaluation on the test posts")
    run_final_evaluation(exp)

    section("Done")


if __name__ == "__main__":
    main()
