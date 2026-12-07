# prepares the NYC Airbnb data for the price-bracket classifier.
# run from repo root: python3 -m src.data.preprocessing

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

NUMERIC = [
    "latitude",
    "longitude",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
]
CATEGORICAL = ["neighbourhood_group", "room_type"]


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def clean(df):
    df = df[df["price"] > 0].copy()
    # listings with no reviews have no reviews_per_month; fill with 0
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    return df[NUMERIC + CATEGORICAL + ["price"]]


def build_features(df):
    # build feature matrix X
    dummies = pd.get_dummies(df[CATEGORICAL], dtype=float)
    dummies = dummies.drop(columns=["neighbourhood_group_Manhattan", "room_type_Entire home/apt"])

    X = pd.concat([df[NUMERIC], dummies], axis=1)
    X["borough"] = df["neighbourhood_group"]  # kept for worst-borough objective
    X["price"] = df["price"]
    return X


def split(X, seed):
    # stratify by borough so the small boroughs show up in every split
    # 70/15/15 split
    train, rest = train_test_split(X, test_size=0.30, stratify=X["borough"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["borough"], random_state=seed)
    return train, val, test


def main():
    config = load_config()
    seed = config["random_seed"]
    out_dir = Path(config["data"]["processed_dir"])

    raw = pd.read_csv(config["data"]["raw_path"])
    df = clean(raw)
    X = build_features(df)
    train, val, test = split(X, seed)

    # price cutoffs come from the training split only as terciles
    low_cut, high_cut = train["price"].quantile([1 / 3, 2 / 3])

    scaler = StandardScaler()
    scaler.fit(train[NUMERIC])

    splits = {"train": train, "val": val, "test": test}
    for name, part in splits.items():
        part = part.copy()
        part[NUMERIC] = scaler.transform(part[NUMERIC])
        # 0 = low (<= low_cut), 1 = medium, 2 = high (> high_cut)
        part["bracket"] = np.digitize(part["price"], [low_cut, high_cut], right=True)
        part.to_csv(out_dir / f"{name}.csv", index=False)
        print(name, len(part), np.bincount(part["bracket"]))

    feature_cols = [c for c in train.columns if c not in ("borough", "price")]
    info = {
        "low_cut": float(low_cut),
        "high_cut": float(high_cut),
        "features": feature_cols,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
    with open(out_dir / "prep_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print("cutoffs:", low_cut, high_cut)
    print("num features:", len(feature_cols))


if __name__ == "__main__":
    main()
