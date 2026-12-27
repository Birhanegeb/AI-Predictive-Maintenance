# Predictive Maintenance Classification

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-modeling-F7931E?logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-reproducible%20analysis-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/status-research%20prototype-2E7D32)

An end-to-end machine learning classification for detecting industrial machine failures and classifying their likely failure mode from operating-condition and sensor data.

It combines exploratory data analysis, preprocessing, imbalance-conscious modeling, explainability visualizations, cross-validation, and saved models in one reproducible Jupyter workflow.

> **Portfolio focus:** This project demonstrates practical tabular machine learning for an industrial use case, with particular attention to rare-event evaluation. It is a classification study, not a production deployment or remaining-useful-life system.

## Results at a glance

| Measure | Reported result |
| --- | --- |
| Dataset | 10,000 synthetic industrial observations |
| Prediction tasks | Binary failure detection and multi-class failure-type classification |
| Failure types | Tool wear, heat dissipation, power, overstrain, and random failure |
| Validation strategy | Stratified 80/20 split and 10-fold stratified cross-validation |
| Binary result (failure / no failure) | Random Forest: **0.8565 10-fold macro F1**; hold-out **0.98 accuracy**, **0.72 failure recall** |
| Six-class result (failure type) | Bagging **0.5569**, Random Forest **0.5387** 10-fold macro F1 |
| Binary ROC-AUC | Random Forest: **0.970** on the hold-out set |

Detecting *that* a machine fails works much better than identifying *how* it fails. In the six-class task, no model detects any of the 18 random failures, and Random Forest finds only 7% of tool wear failures. Macro F1 is emphasized because accuracy is misleading here: always predicting "no failure" would already score about 0.97.

## Why this project matters

Unexpected equipment failure can create downtime, production bottlenecks, quality issues, and emergency maintenance costs. A useful predictive-maintenance workflow must therefore do more than maximize accuracy on the majority class: it should preserve rare failure examples, expose the trade-offs between false alarms and missed failures, and provide outputs that maintenance and engineering teams can investigate.

This project addresses those requirements by:

- inspecting the data before modeling through univariate and multivariate EDA;
- detecting extreme observations with z-scores and Isolation Forest;
- exploring conservative Winsorization as a way to limit extreme sensor values;
- removing identifier-like fields that do not represent machine behavior;
- representing failure modes as explicit model features and multi-class labels;
- comparing interpretable and non-linear model families;
- evaluating models with confusion matrices, classification reports, macro F1, and macro ROC curves;
- saving supporting figures, and trained estimators locally when the notebook is run.

## Workflow

```text
AI4I 2020 sensor data
        |
        v
Data quality checks and exploratory analysis
        |
        v
Outlier analysis (Winsorization explored, not used for modeling)
        |
        v
Identifier removal + categorical encoding + feature preparation
        |
        v
Stratified train/test split and imbalance-aware training
        |
        v
KNN | Decision Tree | Random Forest | MLP | Bagging
        |
        v
Confusion matrices + classification reports + macro F1 + ROC/AUC
        |
        v
Locally saved models and feature-importance visualizations
```

## Dataset and source

The project uses the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), originally published through the [UCI Machine Learning Repository](https://archive.ics.uci.edu/). The local copy is stored at [`dataset/ai4i2020.csv`](dataset/ai4i2020.csv).

The dataset contains:

- product type (`L`, `M`, `H`);
- air temperature and process temperature, measured in Kelvin;
- rotational speed, measured in revolutions per minute;
- torque, measured in Newton-metres;
- tool wear, measured in minutes;
- a binary `Target` indicating machine failure;
- a `Failure Type` label describing the observed failure mode. Its six classes are:
        - `No Failure`;
        - `Tool Wear Failure`;
        - `Heat Dissipation Failure`;
        - `Power Failure`;
        - `Overstrain Failure`;
        - `Random Failures`.

The notebook identifies strong class imbalance: 9,661 normal-operation observations (`Target = 0`, 96.61%) and 339 failure observations (`Target = 1`, 3.39%). The rarest category is `Random Failures`, with 18 observations. `UDI` and `Product ID` are treated as identifiers rather than predictive operating variables.

### Exploratory data analysis (EDA)

The EDA stage establishes data quality, class structure, feature behavior, and relationships before modeling:

- **Data quality:** inspected dimensions, data types, descriptive statistics, missing values, and duplicate rows. The dataset has 10,000 rows, 10 columns, no missing values, and no duplicate rows.
- **Target and category distributions:** used count plots, bar charts, and pie charts to show the severe normal-versus-failure imbalance and the distribution of machine types and failure modes.
- **Numerical feature distributions:** used histograms, density views, and box plots for air temperature, process temperature, rotational speed, torque, tool wear, `UDI`, and `Target`.
- **Feature relationships:** used a correlation heatmap, a target-colored pair plot, and a bubble chart relating rotational speed, torque, tool wear, machine type, and failure status.
- **Outlier investigation:** compared z-score distributions with multivariate Isolation Forest results. Extreme values were concentrated mainly around rotational speed, torque, and tool wear, which motivated the Winsorization experiment.

The generated EDA figures are available in [`assets/`](assets/), including [`assets/machine_failure_distribution.png`](assets/machine_failure_distribution.png), [`assets/correlation_heatmap.png`](assets/correlation_heatmap.png), [`assets/pairplot_numerical_features_target.png`](assets/pairplot_numerical_features_target.png), and [`assets/isolation_forest_outlier_detection.png`](assets/isolation_forest_outlier_detection.png).

### Preprocessing

1. Inspect shape, data types, missing values, duplicates, distributions, and correlations.
2. Use Isolation Forest and z-score visualizations to investigate anomalous observations.
3. Explore conservative Winsorization of rotational speed, torque, and tool wear. The reported models are trained on the original, unclipped values.
4. Encode `Type` as an ordered category and expand failure modes into binary indicators for the multi-class workflow.
5. Exclude identifiers and target-derived columns from the final feature matrix.
6. Use stratification for the binary train/test split and cross-validation to preserve rare classes.

## Modeling Approch

### Binary and multi-class classification

The notebook treats the problem as two related supervised-learning tasks:

#### 1. Binary classification: will the machine fail?

- **Target:** `Target`, where `0` means no failure and `1` means failure.
- **Features:** machine type, air temperature, process temperature, rotational speed, torque, and tool wear.
- **Excluded fields:** `UDI`, `Product ID`, `Failure Type`, and failure-type indicator columns, preventing the failure-mode labels from directly entering the binary model.
- **Evaluation:** stratified 80/20 train/test split, classification report, and confusion matrix.
- **Reported Random Forest result:** `0.98` accuracy, `0.87` macro F1, and `0.72` recall for the failure class. The test confusion matrix contains 49 correctly detected failures, 19 missed failures, 15 false alarms, and 1,917 correctly identified normal cases.

The 10-fold cross-validation table for this binary task is:

| Model | 10-fold macro F1 | Hold-out ROC-AUC |
| --- | ---: | ---: |
| Random Forest | 0.8565 | 0.970 |
| Bagging | 0.8481 | 0.960 |
| MLP | 0.8323 | 0.969 |
| Decision Tree | 0.7941 | 0.797 |
| KNN | 0.7431 | 0.830 |

This framing is useful when the maintenance decision is simply whether an intervention or inspection should be triggered.

#### 2. Multi-class classification: what type of failure is likely?

- **Target:** six classes: `No Failure`, `Tool Wear Failure`, `Heat Dissipation Failure`, `Power Failure`, `Overstrain Failure`, and `Random Failures`.
- **Feature construction:** the original failure-type field is converted into one-hot indicators (`TWF`, `HDF`, `PWF`, `OSF`, and `RNF`) for analysis, then those target-derived indicators are removed from the final model feature matrix. This keeps the model focused on operating measurements when predicting failure type.
- **Models compared:** KNN, Decision Tree, Random Forest, MLP, and Bagging.
- **Evaluation:** 10-fold stratified cross-validation using macro F1, plus per-class recall and a confusion matrix from the out-of-fold predictions.

The executed cross-validation reports:

| Model | 10-fold macro F1 | Std across folds |
| --- | ---: | ---: |
| Bagging | 0.5569 | 0.0435 |
| Random Forest | 0.5387 | 0.0321 |
| Decision Tree | 0.5359 | 0.0436 |
| MLP | 0.5343 | 0.0390 |
| KNN | 0.3981 | 0.0781 |

Recall per class:

| Failure type | KNN | Decision Tree | Random Forest | MLP | Bagging |
| --- | ---: | ---: | ---: | ---: | ---: |
| No Failure | 1.00 | 0.94 | 0.98 | 1.00 | 1.00 |
| Heat Dissipation Failure | 0.19 | 0.78 | 0.92 | 0.54 | 0.79 |
| Power Failure | 0.38 | 0.66 | 0.84 | 0.76 | 0.66 |
| Overstrain Failure | 0.50 | 0.60 | 0.87 | 0.82 | 0.69 |
| Tool Wear Failure | 0.02 | 0.44 | 0.07 | 0.00 | 0.02 |
| Random Failures | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Bagging scores slightly higher than Random Forest, but the gap is within the fold-to-fold spread. The Decision Tree finds more tool wear failures only by raising many false alarms (6% precision).

All 18 `Random Failures` rows have `Target = 0`, and the operating measurements show no usable signal for them. With so few examples, this class is effectively not learnable here.

![Six-class confusion matrix, Random Forest](assets/multiclass_confusion_matrix.png)

### Models compared

| Model | Role in the study | File created by the notebook |
| --- | --- | --- |
| K-Nearest Neighbors | Non-parametric distance-based baseline | `models/knn_model.joblib` |
| Decision Tree | Interpretable rule-based model | `models/decision_tree_model.joblib` |
| Random Forest | Feature-randomized tree ensemble with class balancing | `models/random_forest_model.joblib` |
| MLP Classifier | Non-linear neural-network comparison | `models/mlp_model.joblib` |
| Bagging Classifier | Ensemble of balanced decision-tree estimators | `models/bagging_model.joblib` |

The `.joblib` files are not stored in the repository. Run the notebook to create them in `models/`. They are the **binary** classifiers.

Feature importance is calculated from the binary Bagging ensemble to make its predictions easier to inspect.

## Visual analysis

The repository includes generated figures covering data quality, distributions, relationships, outliers, model diagnostics, and interpretability. A few representative outputs are shown below.

### Failure distribution

![Machine failure distribution](assets/machine_failure_distribution.png)

### Correlation analysis

![Correlation heatmap](assets/correlation_heatmap.png)

### Model comparison

![ROC curves for binary failure detection](assets/roc_curves_binary.png)

### Ensemble interpretability

![Bagging feature importance](assets/bagging_feature_importance.png)

Additional plots are available in [`assets/`](assets/), including pair plots, missing-value checks, Isolation Forest results, preprocessing comparisons, confusion matrices, and decision-tree visualizations.

## Reproduce the analysis

### 1. Clone the repository

```bash
git clone https://github.com/Birhanegeb/AI-Predictive-Maintenance.git
cd AI-Predictive-Maintenance
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

On Windows, activate with:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter notebook Predictive_maintenance.ipynb
```

Run the notebook from top to bottom. The workflow creates or refreshes generated files in `assets/` and `models/`. Because later cells depend on dataframes created earlier, restarting the kernel and selecting **Run All** is the most reliable execution path.

## Repository structure

```text
.
├── Predictive_maintenance.ipynb     # Complete EDA, preprocessing, modeling, and evaluation
├── dataset/
│   └── ai4i2020.csv                 # Input dataset
├── assets/                           # EDA, evaluation, and explainability figures
├── models/                           # Model plots; .joblib files are created locally
├── requirements.txt                  # Python dependencies
├── settings.json                     # Workspace interpreter configuration
├── README.md                         # Project Documentation
```

## Engineering takeaways

- **Check what a score measures:** a strong binary result says little about how well individual failure types are recognised.
- **Metric choice matters:** macro F1 gives rare failure types a meaningful voice instead of allowing the majority class to dominate the headline score.
- **Outliers require domain judgment:** clipping extreme values preserves scarce failure observations better than deleting them outright.
- **Model comparison should be purposeful:** KNN, tree models, ensembles, and an MLP provide different trade-offs between interpretability, non-linearity, and robustness.
- **Explainability supports adoption:** confusion matrices, shallow tree diagrams, and ensemble feature importance make model behavior easier to discuss with non-ML stakeholders.
- **Reproducibility is part of the deliverable:** dependencies, a single executable notebook, and saved figures are included in the repository; running the notebook recreates the models.

## Limitations and next steps

This repository uses a synthetic, static tabular dataset. It does not include machine histories, timestamps, maintenance interventions, costs, or true time-to-failure labels. The resulting models should therefore be interpreted as failure classification examples rather than production prognostics.

For a production-grade extension, the next steps would be:

- fit preprocessing and feature transformations inside an explicit scikit-learn `Pipeline`;
- add leakage-focused validation using time-ordered machine histories;
- tune decision thresholds against maintenance costs and service-level objectives;
- calibrate probabilities and monitor drift after deployment;
- validate on real operational data and document data, model, and fairness governance;
- expose the selected model through a tested inference API or monitoring application.

## Author

**Birhane** — MSc Data Engineering student

This project is part of a portfolio demonstrating applied data analysis, machine learning, model evaluation, and industrial problem framing.