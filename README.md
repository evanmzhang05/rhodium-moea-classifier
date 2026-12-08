# Multi-Objective vs. Single-Objective Training of an ML Classifier with Rhodium

**Author:** Evan Zhang (emz44) \
**Course:** ENMGT5980: Decision Framing and Analytics, Cornell University, Fall 2026

A multinomial logistic regression classifier sorts NYC Airbnb listings into low, medium and high price brackets. Instead of training it on a single loss, Rhodium's NSGA-II searches directly over the model's 42 weights against three objectives: overall error, worst-borough error and severe (two-bracket) error. The resulting Pareto set is compared with single-objective baselines trained with L-BFGS and SGD in scikit-learn.

## Data

NYC Airbnb Open Data (2019) from Kaggle:
https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data

Download `AB_NYC_2019.csv` into `data/raw/`. **The raw and processed data are not tracked in this repo.**

## Repository structure

```
configs/          paths and random seed
data/raw/         raw Kaggle CSV
data/processed/   train/val/test splits, generated via `src/data/preprocessing.py`
results/          baseline and NSGA-II results, reference set, test scores
results/figures/  figures for the report
src/data/         cleaning, features, split, cutoffs, scaling
src/models/       objectives, baselines, Rhodium optimization, analysis
src/utils/        plotting code
```

## How to run

From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 -m src.data.preprocessing    # builds train/val/test splits in data/processed/
python3 -m src.models.train_model    # trains baselines, writes results/

# NSGA-II runs used in the report (writes results/)
for seed in 42 43 44; do python3 -m src.models.optimize --nfe 50000 --seed $seed; done
python3 -m src.models.optimize --nfe 100000 --seed 42

python3 -m src.models.analyze        # reference set, test scores, figures
```