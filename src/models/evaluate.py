# objective functions shared by the baselines and the rhodium model.
# all three are error rates, so lower is better.

import json

import numpy as np
import pandas as pd

BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]


def load_split(name, processed_dir="data/processed"):
    with open(f"{processed_dir}/prep_info.json") as f:
        features = json.load(f)["features"]
    df = pd.read_csv(f"{processed_dir}/{name}.csv")
    return df[features].to_numpy(), df["bracket"].to_numpy(), df["borough"].to_numpy()


def predict(weights, X):
    # weights is 3 x 14: one row per bracket, last column is the intercept
    scores = X @ weights[:, :-1].T + weights[:, -1]
    return np.argmax(scores, axis=1)


def overall_error(y, pred):
    return np.mean(pred != y)


def worst_borough_error(y, pred, borough):
    errors = [np.mean(pred[borough == b] != y[borough == b]) for b in BOROUGHS]
    return max(errors)


def severe_error(y, pred):
    # low predicted as high, or high predicted as low
    return np.mean(np.abs(pred - y) == 2)


def score(y, pred, borough):
    return {
        "overall_error": overall_error(y, pred),
        "worst_borough_error": worst_borough_error(y, pred, borough),
        "severe_error": severe_error(y, pred),
    }
