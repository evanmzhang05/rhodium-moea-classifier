# builds the reference set, re-scores everything on val and test,
# picks the representative solutions and makes the figures.
# run from repo root: python3 -m src.models.analyze

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.evaluate import BOROUGHS, load_split, predict, score
from src.utils import plots

RUNS = ["nfe50000_seed42", "nfe50000_seed43", "nfe50000_seed44", "nfe100000_seed42"]
OBJECTIVES = ["overall_error", "worst_borough_error", "severe_error"]
WEIGHT_COLS = [f"w{i}" for i in range(42)]


def nondominated(F):
    # keep rows that no other row beats on every objective
    keep = []
    for i in range(len(F)):
        dominated = np.any(np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1))
        if not dominated:
            keep.append(i)
    return keep


def add_scores(df, weights_list, splits):
    for split, (X, y, b) in splits.items():
        scores = [score(y, predict(w, X), b) for w in weights_list]
        for o in OBJECTIVES:
            df[f"{o}_{split}"] = [s[o] for s in scores]
    return df


def main():
    results = Path("results")
    fig_dir = results / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    splits = {name: load_split(name) for name in ["train", "val", "test"]}

    # reference set: pool every final front, drop duplicates, keep the nondominated models
    pooled = pd.concat([pd.read_csv(results / f"pareto_{r}.csv").assign(run=r) for r in RUNS])
    pooled = pooled.drop_duplicates(subset=OBJECTIVES).reset_index(drop=True)
    ref = pooled.iloc[nondominated(pooled[OBJECTIVES].to_numpy())].reset_index(drop=True)
    ref_weights = [row[WEIGHT_COLS].to_numpy(dtype=float).reshape(3, 14) for _, row in ref.iterrows()]
    ref = add_scores(ref[WEIGHT_COLS + ["run"]].copy(), ref_weights, splits)
    print("pooled solutions:", len(pooled), "reference set:", len(ref))

    base_weights = [np.load(results / f"{m}_weights.npy") for m in ["lbfgs", "sgd"]]
    baselines = add_scores(pd.DataFrame(index=["lbfgs", "sgd"]), base_weights, splits)

    # representative solutions are picked on the validation split, not test
    val = ref[[f"{o}_val" for o in OBJECTIVES]]
    scaled = (val - val.min()) / (val.max() - val.min())
    picks = {
        "best_accuracy": val["overall_error_val"].idxmin(),
        # closest to the ideal point (0, 0, 0) after scaling each objective to [0, 1]
        "compromise": np.sqrt((scaled ** 2).sum(axis=1)).idxmin(),
        # lowest severe error, ties broken by overall error
        "fewest_severe": val.sort_values(["severe_error_val", "overall_error_val"]).index[0],
    }
    print("best accuracy model also has the lowest worst-borough error on val:",
          val.loc[picks["best_accuracy"], "worst_borough_error_val"] == val["worst_borough_error_val"].min())
    reps = ref.loc[list(picks.values())].copy()
    reps.index = list(picks.keys())

    # how many reference-set models beat L-BFGS on all three objectives
    for split in ["train", "test"]:
        cols = [f"{o}_{split}" for o in OBJECTIVES]
        F, lb = ref[cols].to_numpy(), baselines.loc["lbfgs", cols].to_numpy()
        n = np.sum(np.all(F <= lb, axis=1) & np.any(F < lb, axis=1))
        print(f"models dominating lbfgs on {split}:", n)

    # table of test scores for the report
    test_cols = [f"{o}_test" for o in OBJECTIVES]
    table = pd.concat([baselines[test_cols], reps[test_cols]])
    table.columns = OBJECTIVES
    table.to_csv(results / "test_table.csv")
    print(table.round(3))

    # per-borough test error for the same five models
    X, y, b = splits["test"]
    models = dict(zip(["lbfgs", "sgd"], base_weights))
    models.update({name: ref_weights[i] for name, i in picks.items()})
    borough = pd.DataFrame(
        {name: [np.mean(predict(w, X)[b == bb] != y[b == bb]) for bb in BOROUGHS] for name, w in models.items()},
        index=BOROUGHS,
    ).T
    borough.to_csv(results / "borough_errors_test.csv")
    print(borough.round(3))

    ref.to_csv(results / "reference_set.csv", index=False)
    reps.to_csv(results / "representative_solutions.csv")

    plots.tradeoffs(ref, reps, baselines, "train", fig_dir / "tradeoffs_train.png")
    plots.tradeoffs(ref, reps, baselines, "test", fig_dir / "tradeoffs_test.png")
    plots.parallel(ref, reps, baselines, "test", fig_dir / "parallel_test.png")
    curves = {
        "Seed 42, 100k": pd.read_csv(results / "hypervolume_nfe100000_seed42.csv"),
        "Seed 43, 50k": pd.read_csv(results / "hypervolume_nfe50000_seed43.csv"),
        "Seed 44, 50k": pd.read_csv(results / "hypervolume_nfe50000_seed44.csv"),
    }
    plots.hypervolume(curves, fig_dir / "hypervolume.png")
    counts = {bb: int(np.sum(b == bb)) for bb in BOROUGHS}
    plots.borough_errors(borough, counts, fig_dir / "borough_errors_test.png")
    print("figures saved to", fig_dir)


if __name__ == "__main__":
    main()
