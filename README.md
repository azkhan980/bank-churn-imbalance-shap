# Predicting Customer Churn in the Banking Sector Using Machine Learning Techniques

Code and results for the paper of the same name by Azeem Ahmed Khan (School of Architecture, Computing and Engineering, University of East London). The paper extends the author's MSc Data Science dissertation.

The study compares five classifiers (logistic regression, decision tree, random forest, XGBoost and an RBF support vector machine) under four ways of handling class imbalance (none, class weighting, SMOTE and SMOTE-NC) on the public Kaggle bank churn dataset (10,000 customers, 20.37% churn). It then checks whether the results hold up under repeated cross-validation and significance testing, how much of SMOTE's benefit comes from the decision threshold, and whether SHAP agrees with the models' built-in importance scores.

## Main results

- The dissertation pipeline is reproduced exactly: XGBoost with SMOTE gives 0.8715 accuracy, 0.6291 F1 and 0.8681 ROC-AUC on the held-out test set.
- Plain SMOTE, applied after one-hot encoding, gives values that are neither 0 nor 1 to between 29% and 50% of synthetic customers in every binary column.
- Random forest with class weighting has the best mean rank over 5×5 repeated cross-validation (F1 0.617 ± 0.016), but its lead over the XGBoost configurations is not significant after Holm correction.
- With a tuned decision threshold, the F1 gap between XGBoost without and with SMOTE falls from 0.042 to 0.011.
- SHAP ranks age, number of products and active membership as the top three predictors for every tree model examined. XGBoost's gain importance places gender second.

## Experiment stages

| Stage | What it does |
|---|---|
| Diagnostic | Counts invalid values in SMOTE's synthetic records |
| 1 | Tunes each of the 20 configurations on an 80/20 stratified split (seed 42, 3-fold grid search on F1) and scores it on the test set |
| 2 | Bootstrap 95% confidence intervals and McNemar tests on the test set |
| 3 | 5×5 repeated stratified cross-validation, Friedman test and corrected resampled t-tests (Nadeau and Bengio) with Holm correction |
| 4 | F1-optimal and cost-based decision thresholds for the final model |
| 5 | SHAP against built-in importance for the final model |
| 5b | SHAP against gain importance for XGBoost with SMOTE (the dissertation model) |
| 6 | Threshold tuning for XGBoost under Baseline, SMOTE and class weighting |

## How to run

1. Download `Churn_Modelling.csv` from Kaggle: https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling
2. Put it in the same folder as `paper05_experiments.py`.
3. Install the packages:

   ```
   pip install -r requirements.txt
   ```

4. Run a quick check (about 3 minutes):

   ```
   python paper05_experiments.py --quick
   ```

5. Run the full experiment:

   ```
   python paper05_experiments.py --n-jobs 2
   ```

The full run took 21.6 minutes on a laptop with an Intel Core i5-8350U, 8 GB of RAM and no GPU. Finished stages are cached in `paper05_results/cache`, so an interrupted run carries on where it stopped.

## Output

Everything is written to `paper05_results/`:

- `tables/` holds all result tables as CSV files (T0 to T11).
- `figures/` holds all figures as PNG files.
- `environment.json` records the package versions used.
- `run_summary.txt` gives the final model, the chosen thresholds and the runtime.

The tables and figures from the author's run are included in this repository.

## Environment

Python 3.12.10, scikit-learn 1.10.0, imbalanced-learn 0.14.2, XGBoost 3.4.1, SHAP 0.54.1, pandas 3.1.2 and NumPy 2.5.5. The random seed is 42 throughout.

## Data

The dataset is not included here. Download it from Kaggle using the link above.

## Use of AI tools

Claude (Anthropic) helped write parts of this code (Stages 2 to 6) and helped draft the paper. The author ran every experiment and checked every reported result.

## Citation

The paper is submitted for publication. Citation details will be added once it is published.

## Licence

MIT. See `LICENSE`.
