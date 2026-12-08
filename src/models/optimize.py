# trains the classifier with rhodium's NSGA-II on the three objectives.
# the levers are the 42 model weights (3 brackets x 13 features + intercept).
# run from repo root: python3 -m src.models.optimize --nfe 1000 --seed 42

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rhodium import Model, Parameter, RealLever, Response, optimize

from src.models.convergence import history
from src.models.evaluate import load_split, predict, score

N_WEIGHTS = 42
BOUND = 5.0


def make_model(X, y, borough):
    def errors(**w):
        weights = np.array([w[f"w{i}"] for i in range(N_WEIGHTS)]).reshape(3, 14)
        s = score(y, predict(weights, X), borough)
        return s["overall_error"], s["worst_borough_error"], s["severe_error"]

    model = Model(errors)
    model.parameters = [Parameter(f"w{i}") for i in range(N_WEIGHTS)]
    model.responses = [
        Response("overall_error", Response.MINIMIZE),
        Response("worst_borough_error", Response.MINIMIZE),
        Response("severe_error", Response.MINIMIZE),
    ]
    model.levers = [RealLever(f"w{i}", -BOUND, BOUND) for i in range(N_WEIGHTS)]
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nfe", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # platypus uses python's random module
    random.seed(args.seed)

    X, y, borough = load_split("train")
    model = make_model(X, y, borough)

    start = time.time()
    # same NSGA-II as before, but it also records hypervolume as it runs
    output = optimize(model, "TrackedNSGAII", args.nfe, module="src.models.convergence")
    print("time (s):", round(time.time() - start, 1))

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    name = f"nfe{args.nfe}_seed{args.seed}"

    df = output.as_dataframe()
    df.to_csv(out_dir / f"pareto_{name}.csv", index=False)

    hv = pd.DataFrame(history, columns=["nfe", "hypervolume"])
    hv.to_csv(out_dir / f"hypervolume_{name}.csv", index=False)

    print("pareto solutions:", len(df))
    print(df[["overall_error", "worst_borough_error", "severe_error"]].describe().round(3))
    print("final hypervolume:", round(hv["hypervolume"].iloc[-1], 4))


if __name__ == "__main__":
    main()
