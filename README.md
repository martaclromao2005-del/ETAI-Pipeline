# Baseline Predictive Pipeline -- ETAI
# Marta Romão 20231834

## Introduction

The task: predict two-year recidivism using ProPublica's COMPAS
dataset -- the data behind a real 2016 investigation into a risk-
assessment algorithm actually used by US courts to help inform bail and sentencing decisions. 


## Project structure

```
.
├── main.py                  # entry point: train, evaluate and save the model
├── main_adults.py
├── predict.py               # entry point: predict a new CSV with the saved model (week 10)
├── config.yaml               # all tunable settings live here
├── config_adults.yaml
├── requirements.txt
├── src/
│   ├── data.py               # loading
│   ├── preprocessing.py      # row-preserving cleaning (incl. domain-rule checks), training-only de-duplication, deployable preprocessing pipeline, and the split that locks the final test set away (week 4)
│   ├── model.py               # model construction (incl. the oblique random forest and AdaBoost builders, week 6; XGBoost, week 8) + VoteSelector, the feature-selection step (week 8) + build_pipeline(): preprocessing + selection + model as one estimator (week 5)
│   ├── evaluate.py           # stratified k-fold cross-validation, out-of-fold report + fairness check (week 4), corrected paired test to compare two models (week 6), several metrics and out-of-fold probabilities (week 7)
│   ├── tuning.py             # hyperparameter tuning with Optuna + nested cross-validation (week 5)
│   └── results.py            # saves each run's report to disk, and its scores to the runs table (week 7)
├── results/                  # created automatically -- one report per run + runs.csv, the table of all runs (not tracked in git)
├── results_adults/           # created automatically -- for the new data        
├── models/                   # created automatically -- model.joblib, the final fitted pipeline (not tracked in git)
└── data/
    ├── compas_two_year_recidivism.csv
    ├── compas_new_people.csv  # 20 people without the target, to try predict.py
    ├── README.md              # problem description + full data dictionary
    ├── adult_new.csv          
    ├── adult_train.csv   
    └── ADULTS_README.md
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Practical class focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |
| 3 | EDA + preprocessing -- diagnose the data, then fix it | `src/data_diagnostics.py` (missingness-mechanism test via chi-square + Cramér's V, domain-rule invalid-value detection, two-way duplicate check) and `src/preprocessing.py` (leak-safe category cleanup, mechanism-matched imputation with `_was_missing` indicators for MNAR columns, a deployable `ColumnTransformer`, **and** the train/test split itself, all in the one file rather than split across two) replace the old naive `dropna()`/`pd.get_dummies()` preprocessing; encoder/scaler pair (target encoding + standard scaling) chosen by an empirical grid over 15 repeated splits, checked against the runner-up with a paired comparison so the win isn't just noise; three redundant columns (found via correlation + VIF) dropped; `config.yaml` gains `diagnostics` and `preprocessing` sections -- see "Preprocessing decisions" below. Threshold-independent metrics (ROC-AUC/PR-AUC) and a calibration check are deliberately **not** added yet -- not yet |
| 4 | Preprocessing inside the pipeline + cross-validation -- evaluating a model honestly | A **locked final test set** (20%, stratified, seed 42) is set aside by `split_dev_test()` (replaces `split_train_test()`) and never scored; models are now judged by **stratified 5-fold cross-validation** of the whole pipeline (preprocessing + model) on the development set, reported per fold with mean ± std and the train-validation gap; the classification report and fairness check now use out-of-fold predictions; target encoding switched to scikit-learn's cross-fitting `TargetEncoder` (a row's own label never leaks into its own encoding), encoder/scaler set by hand in `config.yaml` (target encoding + robust scaling, reasons in the comments); **two fixes** in `clean_dataset()`: genuine `NaN`s in categorical columns were being turned into the string `"nan"` (a fake category), so 229 `c_charge_degree` gaps were never imputed or flagged -- fixed in `config.yaml` alone: `"nan"` added to `diagnostics.placeholder_tokens` (the category cleanup's last step turns listed tokens into `NaN`, after its text conversion); and it no longer drops rows -- de-duplication moved to a separate, training-only `drop_duplicate_rows()` (run before the dev/test split), so the same cleaning can run on new data where every row needs a prediction; `src/data_diagnostics.py` removed -- its one cleaning function (`flag_invalid_values`) moved into `preprocessing.py`, and the EDA-only checks (missingness test, duplicate counts) live in the EDA notebooks, not in every pipeline run; `dummy` (majority-class) model added as the floor to beat, and `random_forest` registered (sensible defaults, untuned); the final model is refit on the whole development set after CV; `config.yaml` gains `test_set` and `cv` sections -- see "Model evaluation" below |
| 5 | Hyperparameter tuning without leakage | New `src/tuning.py`: hyperparameters are tuned with **Optuna** (seeded TPE sampler) on the development set only -- every candidate is scored by stratified 5-fold CV of the **whole** pipeline (preprocessing re-fit in every fold of every trial), on the same folds for every candidate; the tuning procedure is estimated honestly by **nested cross-validation** (the tuning repeated inside each outer CV fold, scored on the outer fold it never saw), whose out-of-fold predictions now feed the classification report and fairness check; the reported "best trial" score is shown next to the nested one as an optimism check; the final model is the tuned pipeline refit on all development rows; `build_pipeline()` in `src/model.py` now builds the preprocessing + model `Pipeline` (one place to add a learned step later); `config.yaml` gains a `tuning` section (on/off, trials, inner folds, seed, one search space per model type) and the model becomes the decision tree; `optuna` added to `requirements.txt`. The locked test set is still untouched -- see "Hyperparameter tuning" below |
| 6 | Ensembles in depth: random forest, oblique random forest, AdaBoost | Two new model types in `src/model.py`: `oblique_random_forest` (a forest of oblique trees built from scikit-learn parts -- every tree splits on its own random sparse linear combinations of the features, via `SparseRandomProjection` inside `BaggingClassifier`) and `adaboost` (AdaBoost over decision trees of a chosen depth; stumps by default), both registered in `_MODELS`; the random forest is now the model `main.py` runs (200 trees, all CPU cores); `config.yaml` gains search spaces for the three ensembles -- the forests tune tree size (`max_depth`, `min_samples_leaf`) and decorrelation (`max_features` / number of combinations) but not the number of trees, AdaBoost tunes its base trees' depth, its number of rounds and its learning rate; `corrected_paired_test()` in `src/evaluate.py` compares two models scored on the same folds (Nadeau & Bengio's corrected paired t-test), so a "winner" is only called when the difference is bigger than fold-to-fold noise; `scipy` listed in `requirements.txt` (it already came with scikit-learn, so nothing new to install) -- see "Ensembles" below |
| 7 | Gradient boosting + evaluating with probabilities | Three new model types in `src/model.py`: `gradient_boosting` (scikit-learn's `GradientBoostingClassifier`: each shallow tree fits the gradient of the log-loss left by the trees before it), `hist_gradient_boosting` (the same idea on binned features: much faster on large data, and it handles missing values itself) and `naive_bayes` (`GaussianNB`, a fast probabilistic baseline); gradient boosting is now the model `main.py` runs, each with its search space in `config.yaml`; evaluation now reports **several metrics** (accuracy, balanced accuracy, precision, recall, F1, F-beta, ROC-AUC, PR-AUC) and one **selection metric** (`cv.selection_metric`, ROC-AUC) that tuning maximises and runs are ranked by; out-of-fold **probabilities** (not just labels) feed the reports, with a confusion matrix; `class_weight: balanced` in the commented examples of the models that support it; new `save_scores()` in `src/results.py`: every run adds a row to `results/runs.csv` (the model and its settings, the score on each fold, the no-model floor and the untuned score on the same folds), so any two runs on the same data and folds can be compared with `corrected_paired_test()`; the printed output was reorganised to be easier to read, with the full tables in the results file (optional: keep your own format if you prefer) -- see "Model evaluation" below |
| 8 | XGBoost + feature selection | New model type `xgboost` (`XGBClassifier`, from the `xgboost` package: gradient boosting with extra regularisation, multi-threaded, handles missing values itself), now the model `main.py` runs, with its search space in `config.yaml`; **feature selection** as a learned step of the Pipeline: new `VoteSelector` class in `src/model.py` (a random forest, gradient boosting and an L1 logistic regression vote; features with at least `min_votes` votes are kept), placed between `"prep"` and `"model"` by `build_pipeline()` when the new `feature_selection` section of `config.yaml` switches it on, so it is re-fitted on the training rows of every fold (never on the rows it is scored on); with tuning on, `select__min_votes` is tuned with the model and assessed by nested CV; the pipeline caches fitted preprocessing and selection steps during a run (`Pipeline(memory=...)`, a temporary folder deleted at the end), so tuning doesn't refit them in every trial; the final model's kept features are printed, and the scoreboard records the selection setting -- see "Feature selection" below |
|9| Change pipeline to different objectives Option A | add config_adults.yalm , main_adults.py and results_adults for out pipeline work with different data |
| 10 | Missing values + a deployable pipeline | The numeric imputer is a config choice (`preprocessing.imputation.numeric_strategy`): `median`, `mean`, `knn` (`KNNImputer`), `iterative` (MICE with one completed dataset, `IterativeImputer`) or `random_forest` (the missForest idea: `IterativeImputer` with a random forest per column); the numeric columns are now scaled **before** they are imputed (scalers ignore gaps when fitting, and KNN needs one scale); none of the imputers looks at the target, so they also run on new data; the runs table and report record the imputer; `main.py` **saves the final fitted pipeline** to `models/model.joblib`; new **`predict.py`**: `python predict.py new.csv predictions.csv` cleans the file with the same rules (no rows dropped) and writes one row per input row (id, probability, prediction); `data/compas_new_people.csv` to try it -- see "Missing values" and "Predicting new data" below |
| 11 | Outliers and anomaly detection | New `AnomalyScore` class in `src/preprocessing.py`: an Isolation Forest or a Local Outlier Factor (`novelty=True`, so it can score new rows) fitted on the training rows of each fold, which appends an `anomaly_score` column (higher = more unusual) to the preprocessed features; `build_pipeline()` places it right after `"prep"` (before feature selection, which can keep or drop it) when the new `anomaly` section of `config.yaml` sets `method` to `isolation_forest` or `lof` (`none` by default); the runs table, the printed header and the report record the anomaly method; nothing changes in `predict.py`: the saved Pipeline already contains the fitted detector -- see "Anomaly scores" below |
## week 2

| **Logistic Regression** | |
|---|---:|
|Train accuracy| 0.679|
|Test accuracy|  0.678|
|Gap (train - test)| +0.001|

Train and test accuracy are nearly identical 0.679 and 0.678 having a gap realy near 0 ,
showing the model generalizes well with no overfitting.

| **Decision Tree** | |
|---|---:|
|Train accuracy| 0.829|
|Test accuracy|  0.633|
| Gap (train - test)| +0.196|

Train accuracy 0.829 is much higher than test accuracy 0.633 having a gap of +0.196 a clear sign of overfitting. 
The tree memorized the training data instead of learning generalizable patterns.

**Overall**
Logistic regression is the more reliable model here. Although its training accuracy is lower, it performs consistently on unseen data. 
The decision tree looks stronger on paper , but that advantage doesn't hold on test data, making it less trustworthy for real predictions.

## week 3
**EDA**
  - ver missing values
  - ver valores que não fazem sentido (?, -)
  - ver duplicados
  - ver multicolinearidade

**Preprocessing** 
- standardizar nome das variaveis
- mudar data types
- remover valores que não fazem sentidos, extremos

| **Logistic Regression** | |
|---|---:|
|Train accuracy| 0.676|
|Test accuracy|  0.657|
|Gap (train - test)| +0.019|

This shows that the model generalizes reasonably well, with only a small difference between training and test performance 
and no strong signs of overfitting.

| **Decision Tree** | |
|---|---:|
|Train accuracy| 0.679|
|Test accuracy|  0.678|
|Gap (train - test)| +0.001|

This suggests that the model generalizes very well to unseen data, with no clear signs of overfitting.

**Overall**
The Decision Tree performs slightly better on the test data, with an accuracy of 0.678 compared to 0.657 for Logistic Regression. It also has a much smaller train-test gap, suggesting more consistent performance between training and unseen data.

Compared to Week 2, the Decision Tree improved significantly on test data, while the difference between training and test accuracy became almost zero. Logistic Regression also remains relatively stable, with only a small gap between train and test performance.

## Week 4

**Cross Validation**

| **Logistic Regression** | |
|---|---:|
|Train accuracy| 0.675 |
|Test accuracy|   0.673|
|Gap (train - test)| +0.002|

This shows that the model generalizes very well, with almost no difference between training and test performance and no clear signs of overfitting.

| **Decision Tree** | |
|---|---:|
|Train accuracy| 0.801|
|Test accuracy|  0.625|
|Gap (train - test)| +0.176|

This suggests that the model performs much better on the training data than on unseen data, indicating a strong sign of overfitting.

| **Random Forest** | |
|---|---:|
| Train accuracy | 0.801 |
| Test accuracy | 0.631 |
| Gap (train - test) | +0.170 |

This also shows a considerable difference between training and test performance, suggesting that the model is overfitting the training data and does not generalize as well to unseen data.

**Overall**
The Logistic Tree performs best on the test data, with an accuracy of 0.673 and the smallest train-test gap (+0.002). Compared to Week 3, its test accuracy improved slightly, while the Decision Tree and Random Forest show stronger signs of overfitting.

## Week 5

The pipeline uses Optuna to try 30 settings per model. Each setting is scored with 5-fold CV on the development set only, so the test set is never used. Nested CV gives the honest score.

| Model | Default: CV mean ± std | Tuned: nested CV mean ± std | Tuning score (best trial) | Optimism | Chosen hyperparameters |
|---|---|---|---|---|---|
| Decision tree | 0.610 ± 0.018 | 0.672 ± 0.017 | 0.679 | +0.002 | `max_depth=6`, `min_samples_leaf=101`, `criterion=gini` |
| Logistic regression | 0.672 ± 0.013 | 0.673 ± 0.016 | 0.678 | +0.002 | `C=0.072` |
| Random forest | 0.647 ± 0.016 | 0.679 ± 0.014 | 0.682 | +0.002 | `n_estimators=124`, `max_depth=5`, `min_samples_leaf=11`, `max_features=log2` |

Tuning helped the decision tree a lot (+0.062) and the random forest a bit (+0.032), both more than the fold-to-fold std. Logistic regression did not improve (+0.001). After tuning, the three models are almost tied (0.672 to 0.679), so tuning did not clearly change the best model. I would report the random forest's nested CV score (0.679), not the best-trial score (0.682), because the best trial is the luckiest result and a bit too optimistic.

**Overall**
Tuning fixed the overfitting. The decision tree went from 0.625 (Week 4) to 0.672, and the random forest from 0.631 to 0.679. Logistic regression stayed at 0.673 because it has little to tune. The train-validation gaps are now small (about +0.01 to +0.02), so the models generalise much better. The three models are now almost tied (0.672 to 0.679), and the random forest is only nominally ahead. Train accuracy looks lower than before, but that is a good sign: the models stopped memorising. 

## Week 6

| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Logistic regression | 0.672 ± 0.013 (+0.003) | 0.673 ± 0.016 (+0.004) | 0.678 | `C=0.0715` |
| Decision tree | 0.613 ± 0.016 (+0.083) | 0.672 ± 0.017 (+0.013) | 0.680 | `max_depth=9`, `min_samples_leaf=95`, `criterion=gini` |
| Random forest | 0.647 ± 0.016 (+0.085) | 0.679 ± 0.013 (+0.011) | 0.682 | `max_depth=11`, `min_samples_leaf=47`, `max_features=0.5` |
| Oblique random forest | 0.645 ± 0.013 (+0.114) | 0.682 ± 0.014 (+0.008) | 0.682 | `tree__max_depth=5`, `tree__min_samples_leaf=3`, `project__n_components=9` |
| AdaBoost | 0.669 ± 0.013 (+0.006) | 0.682 ± 0.017 (+0.004) | 0.684 | `estimator__max_depth=4`, `n_estimators=220`, `learning_rate=0.0251` |


AdaBoostachieved the joint-highest nested-CV acurracy of 0.682 +- 0.017, with Oblique random forest with 0.682 +- 0.014. he tuned hyperparameters fit each model’s design: AdaBoost uses relatively shallow depth-4 trees with 220 boosting rounds and a low learning rate (0.0251), while the Oblique Random Forest uses depth-5 trees and 9 projection components to capture combinations of features; the Random Forest’s depth of 11 and leaf size of 47 help limit overfitting, and the Decision Tree’s depth of 9 and leaf size of 95 keep it relatively regularised.

| Model | Nested CV before features | Nested CV after features | Change | Conclusion |
|---|---:|---:|---:|---|
| Logistic Regression | 0.673 ± 0.016 | 0.676 ± 0.011 | +0.003 | Small improvement |
| Decision Tree | 0.672 ± 0.017 | 0.669 ± 0.010 | -0.003 | Decreased |
| Random Forest | 0.679 ± 0.013 | 0.677 ± 0.010 | -0.002 | Decreased |
| Oblique Random Forest | 0.682 ± 0.014 | 0.674 ± 0.009 | -0.008 | Decreased |
| AdaBoost | 0.682 ± 0.017 | 0.677 ± 0.012 | -0.005 | Decreased |

The new variables do not improve model performance overall. Four of the five models decreased in nested-CV accuracy, while Logistic Regression improved by only 0.003, a gain smaller than its fold-to-fold standard deviation. The largest decrease was for Oblique Random Forest (−0.008). 
Based on these results, I will not keep the new variables.

## Week 7

| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Chosen hyperparameters |
|---|---|---|---|
| Logistic regression | 0.722 ± – (–) | 0.721 ± 0.012 (–) | `C=2.47` |
| Decision tree | 0.593 ± – (–) | 0.716 ± 0.012 (–) | `max_depth=8`, `min_samples_leaf=149`, `criterion=gini` |
| Random forest | 0.686 ± – (–) | 0.727 ± 0.013 (–) | `max_depth=7`, `min_samples_leaf=3`, `max_features=sqrt` |
| Oblique random forest | 0.687 ± – (–) | 0.727 ± 0.011 (–) | `tree__max_depth=12`, `tree__min_samples_leaf=149`, `project__n_components=8` |
| AdaBoost | 0.722 ± – (–) | 0.726 ± 0.014 (–) |  `estimator__max_depth=3`, `n_estimators=349`, `learning_rate=0.291` |
| Gradient boosting | 0.726 ± – (–) | 0.725 ± 0.013 (–) |  `n_estimators=155`, `learning_rate=0.0173`, `max_depth=2`, `min_samples_leaf=4`, `subsample=0.728` |
| HistGradientBoosting | 0.713 ± – (–) | 0.725 ± 0.012 (–) |  `max_iter=155`, `learning_rate=0.0173`, `max_leaf_nodes=4`, `min_samples_leaf=18`, `l2_regularization=0.0016` |
| Naive Bayes | 0.699 ± – (–) | 0.705 ± 0.005 (–) | `var_smoothing=0.0287` |

I chose ROC-AUC as the selection metric. It measures how well the model ranks people by risk across all thresholds, so models are compared without fixing a cut-off that would favour one of them. It is also stable under the class balance of this dataset, and the fairness analysis works on predicted probabilities, so a ranking metric matches how the models are used.

## Week 8

| Run | Feature selection | Default: CV mean (untuned) | Tuned: nested CV mean ± std | Floor | Chosen hyperparameters | Features kept |
|---|---|---:|---:|---:|---|---|
| XGBoost, no selection | off | 0.724 | 0.728 ± 0.013 | 0.500 | `n_estimators=290`, `learning_rate=0.0107`, `max_depth=8`, `min_child_weight=25.9`, `subsample=0.606`, `colsample_bytree=0.591`, `reg_lambda=0.0355`, `reg_alpha=0.0165`, `gamma=2.62` | all |
| XGBoost, with selection | `min_votes=1` | 0.720 | 0.727 ± 0.011 | 0.500 | `n_estimators=228`, `learning_rate=0.0161`, `max_depth=3`, `min_child_weight=4.19`, `subsample=0.728`, `colsample_bytree=0.893`, `reg_lambda=0.0397`, `reg_alpha=0.114`, `gamma=2.96`, `select__min_votes=1` |  numeric__age, numeric__priors_count, numeric__priors_per_adult_year, numeric__priors_any, categorical__age_cat|


With feature selection (min_votes=1), XGBoost keeps 5 of the 16 features and scores 0.727 ± 0.011 in nested CV, against 0.728 ± 0.013 with all features. The difference of −0.0008 is about 15 times smaller than the fold-to-fold spread, and the corrected resampled t-test shows it is not significant (t = −0.35, p ≈ 0.74). So the smaller model is as good as the full one, using less than a third of the inputs. I would keep selection on, because a model with 5 inputs is easier to explain, audit and maintain, and it loses nothing in ROC-AUC. This matters in a sensitive setting like recidivism prediction, where being able to justify each input is valuable.

## Week 9 - Beyond Compas

OPTION A

```run
python main_adults.py
```
New features, removed the function and the imports
Fairness score also removed the function and the imports 

| Run | Feature selection | Default: CV mean ± std (untuned)  | Floor | Chosen hyperparameters | Features kept |
|---|---|---:|---:|---|---|
| XGBoost | `min_votes=2` | 0.911 ± 0.016 |  0.500 | `n_estimators=300`, `learning_rate=0.05`, `max_depth=4` (default, not tuned) | `numeric__age`, `numeric__education_num`, `numeric__capital_gain`, `numeric__capital_loss`, `numeric__hours_per_week`, `categorical__marital_status`, `categorical__occupation`, `categorical__relationship` |
| Gradient boosting | `min_votes=2` | 0.911 ± 0.016 |  0.500 | default (`random_state=42`) | `numeric__age`, `numeric__education_num`, `numeric__capital_gain`, `numeric__capital_loss`, `numeric__hours_per_week`, `categorical__marital_status`, `categorical__occupation`, `categorical__relationship` |
| Hist gradient boosting | `min_votes=2` | 0.905 ± 0.015 |  0.500 | default (`class_weight=balanced`) | `numeric__age`, `numeric__education_num`, `numeric__capital_gain`, `numeric__capital_loss`, `numeric__hours_per_week`, `categorical__marital_status`, `categorical__occupation`, `categorical__relationship` |
| AdaBoost | `min_votes=2` | 0.903 ± 0.016 | 0.500 | `max_depth=1`, `n_estimators=200`, `learning_rate=1.0` | `numeric__age`, `numeric__education_num`, `numeric__capital_gain`, `numeric__capital_loss`, `numeric__hours_per_week`, `categorical__marital_status`, `categorical__occupation`, `categorical__relationship` |
| Logistic regression | `min_votes=2` | 0.897 ± 0.014 | 0.500 | `max_iter=2000`, `class_weight=balanced` | `numeric__age`, `numeric__education_num`, `numeric__capital_gain`, `numeric__capital_loss`, `numeric__hours_per_week`, `categorical__marital_status`, `categorical__occupation`, `categorical__relationship` |
| Oblique random forest | `min_votes=2` | 0.895 ± 0.014 |  0.500 | `n_estimators=200`, `n_components=10` | `numeric__age`, `numeric__education_num`, `numeric__capital_gain`, `numeric__capital_loss`, `numeric__hours_per_week`, `categorical__marital_status`, `categorical__occupation`, `categorical__relationship` |
| Random forest | `min_votes=2` | 0.891 ± 0.015 |  0.500 | `n_estimators=200`, `class_weight=balanced` | `numeric__age`, `numeric__education_num`, `numeric__capital_gain`, `numeric__capital_loss`, `numeric__hours_per_week`, `categorical__marital_status`, `categorical__occupation`, `categorical__relationship`|
| Naive Bayes | `min_votes=2` | 0.876 ± 0.013 | | 0.500 | default |`numeric__age`, `numeric__education_num`, `numeric__capital_gain`, `numeric__capital_loss`, `numeric__hours_per_week`, `categorical__marital_status`, `categorical__occupation`, `categorical__relationship` |
| Decision tree | `min_votes=2` | 0.715 ± 0.019 |  0.500 | `class_weight=balanced` (default depth) | `numeric__age`, `numeric__education_num`, `numeric__capital_gain`, `numeric__capital_loss`, `numeric__hours_per_week`, `categorical__marital_status`, `categorical__occupation`, `categorical__relationship`|

Select features where the same for all models

XGboost and Gradiant boosting where the owns with better results

EM FALTA :
Tunning and prediction file

## Week 10
| Run | Imputer | Model | Feature selection | Default: CV mean ± std (untuned) | Tuned: nested CV mean ± std | Floor |
|---|---|---|---|---:|---:|---:|
| 20261121_124757 | median | Gradient boosting | `min_votes=2` | 0.722 ± 0.012 | 0.726 ± 0.010 | 0.500 |
| 20261121_122942 | KNN | Gradient boosting | `min_votes=2` | 0.722 ± 0.012 | 0.726 ± 0.010 | 0.500 |
| 20261121_123320 | iterative | Gradient boosting | `min_votes=2` | 0.722 ± 0.012 | 0.726 ± 0.010 | 0.500 |
| 20261121_123641 | random forest | Gradient boosting | `min_votes=2` | 0.722 ± 0.012 | 0.726 ± 0.010 | 0.500 |

Features kept: 3 of 16: numeric__age, numeric__priors_count, numeric__priors_per_adult_year

In gradient boosting, the results didn’t change across KNN, iterative, and random forest imputation. This may be because there are no missing values in the dataset, the selected features don’t contain missing values, or there’s an issue in the pipeline.


## Week 11

| Run | Anomaly score | Default: CV mean (untuned) | Tuned: nested CV mean ± std | Change vs none | Corrected test (vs none) | Floor |
|---|---|---:|---:|---:|---|---:|
| 20261206_175151 | none | 0.724 | 0.728 ± 0.013 | – | – | 0.500 |
| 20261206_175636 | isolation_forest | 0.721 | 0.729 ± 0.012 | +0.0016 | t = 1.63, p ≈ 0.18 | 0.500 |
| 20261206_175812 | lof | 0.721 | 0.726 ± 0.013 | −0.0019 | t = −3.10, p ≈ 0.04 | 0.500 |


My hunch was that the score would improve the model, since handling unusual cases can help. It did not hold up. Isolation Forest scored 0.729 against 0.728 without the score. The difference (+0.0016) is much smaller than the standard deviation across folds (0.012) and is not statistically significant (p ≈ 0.18). LOF scored 0.726, slightly worse (−0.0019, p ≈ 0.04), which suggests that the neighbourhood score adds noise. So my hunch was wrong: the score does not help, probably because the model already uses age and priors_count, and being "unusual" says little about who reoffends. I keep none, as it is the simplest option.

## RUN

```Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
powershell
venv\Scripts\activate
python main.py
python predict.py data/compas_new_people.csv predictions.csv 
```
## PUSH
```git add .
git commit -m "comment"
git push
```