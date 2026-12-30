# Medical Screening — Comparative ML Study

A team-based academic machine-learning study comparing classifiers on two tabular datasets, Wisconsin Breast Cancer and Pima Indians Diabetes. This repository contains a cleaned version of the actual analysis notebook: identifiers, submission formatting, Word-report generation and stored outputs were removed. The underlying experimental code is retained, with dataset loading changed to an explicitly supplied local file.

**Research question:** How do standard classifiers perform on different screening datasets when positive-class recall and F1 matter?

## Workflow
1. Inspect the datasets and encode the relevant positive labels consistently.
2. Treat impossible zeros in five Pima measurements as missing values.
3. Use a stratified 80/20 train/test split, median imputation, and optional scaling in pipelines.
4. Compare baseline, KNN, Logistic Regression, and RBF SVM using accuracy, precision, recall, and F1 with stratified five-fold cross-validation.
5. Tune the training-selected best model with GridSearchCV. Compare results on held-out test data.
6. Explore K-Means, silhouette analysis, PCA plots, ARI/NMI, learning curves, nested CV, paired McNemar test, and voting and stacking ensembles.

## Run locally
Python 3.10+ recommended.

```bash
python -m venv .venv
# activate the virtual environment for your OS
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open `medical_screening.ipynb` from the repository root. The breast cancer dataset is supplied by scikit-learn. Provide the authorized headerless Pima CSV following `data/README.md`; no raw medical records are included. You may also set the environment variable `PIMA_CSV` to a path you control. Then run all cells. Charts are written into an ignored `figs/` directory.

## Packaging verification
All analysis cells ran successfully using the scikit-learn breast cancer dataset and a **fictional Pima-shaped fixture** solely to test execution. The real Pima dataset was not available for this check. The fixture and its metrics are excluded. This is a smoke test, not a reproduction of the original medical results.

## Interpretation and responsible use
This is a coursework experiment, not a clinically validated screening or diagnostic product. Scores depend on the data version, seed, split and software versions. The notebook has a limited held-out sample and no external clinical validation. The nested-CV section checks tuning for a model selected earlier; it is not a fully nested comparison over the entire model-selection procedure. Avoid interpreting cluster purity as classification accuracy. Inspect the generated folds and test results yourself.

The original submitted notebook's raw dataset outputs and team details are not included. This copy does not claim sole authorship or a clinical deployment.
