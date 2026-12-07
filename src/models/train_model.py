# trains the single-objective baselines and scores them on the three objectives.
# run from repo root: python3 -m src.models.train_model

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, SGDClassifier

from src.data.preprocessing import load_config
from src.models.evaluate import load_split, predict, score


def get_weights(clf):
    # same 3 x 14 layout the rhodium model will use
    return np.column_stack([clf.coef_, clf.intercept_])


def main():
    seed = load_config()["random_seed"]
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    X_train, y_train, b_train = load_split("train")
    X_test, y_test, b_test = load_split("test")

    models = {
        "lbfgs": LogisticRegression(max_iter=1000),
        "sgd": SGDClassifier(loss="log_loss", random_state=seed),
    }

    rows = []
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        weights = get_weights(clf)
        np.save(out_dir / f"{name}_weights.npy", weights)

        # make sure our predict() gives the same answer as sklearn's
        assert (predict(weights, X_test) == clf.predict(X_test)).all()

        for split, X, y, b in [("train", X_train, y_train, b_train), ("test", X_test, y_test, b_test)]:
            row = {"model": name, "split": split}
            row.update(score(y, predict(weights, X), b))
            rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "baseline_scores.csv", index=False)
    print(results.round(3))


if __name__ == "__main__":
    main()
