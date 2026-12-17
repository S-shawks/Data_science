Synthesis Note — Data Scientist/AI Engineer Technical Test 2026

Project Goal: Build a churn prediction model for a streaming service with three subscription tiers (Basic, Standard, Premium), using 25 features and approximately 31,300 training samples with a ~17.5% churn rate.

DATA QUALITY & PREPROCESSING
- Raw dataset: 31,300 training rows + 6,000 test rows × 25 features + target variable
- Data quality issues identified and addressed:
  • Negative MonthlyCharges (−9.99): corrected/flagged via Charge_Consistency & BillingSyncFlag
  • Negative ViewingHoursPerWeek: corrected to positive values
  • Extreme TotalCharges outlier (999.99): detected, flagged, and removed
  • 300 CustomerID duplicates (multiple snapshots): deduplicated, kept latest snapshot
  • Missing values: UserRating (16.4% missing), WatchlistSize (6%), LastMonthSupportWaitMin only populated when ≥1 support ticket exists
  • PaymentMethod inconsistencies: OneHotEncoded; RetentionCampaign analysis with Treatment vs Control groups

EXPLORATORY FINDINGS (Key Business Insights)
1. RetentionCampaign: Treatment group shows higher churn (17.94%) than Control (16.27%) — campaign may be counterproductive
2. Support wait time: Strong predictor of churn (Spearman ρ=0.254, p<0.001) — each additional wait minute increases churn risk
3. BillingSyncFlag S2/S3: Indicates 84% churn rate — major data leakage feature; these rows should NOT be used for production predictions
4. UserRating missingness: 35.8% churn rate vs 13.9% when rated — missingness itself is a strong predictive signal
5. Subscription tier churn rates: Basic ~18.2%, Standard ~16.8%, Premium ~15.9%

MODELING
- Pipelines: ColumnTransformer (StandardScaler for numerical, OneHotEncoder for categorical) + model
- Models evaluated: LogisticRegression, RandomForest, HistGradientBoosting, XGBoost, LightGBM
- Hyperparameter tuning: Optuna (50 trials) for LightGBM, HistGradientBoosting, RandomForest
- Cross-validation: StratifiedKFold(5, shuffle=True, random_state=42)
- Metrics: ROC-AUC, PR-AUC, Brier score

RESULTS
| Model | CV ROC-AUC | CV PR-AUC | Brier Score |
|-------|------------|-----------|-------------|
| LightGBM (Optuna-tuned) | 0.958 | 0.592 | 0.082 |
| HistGradientBoosting (Optuna) | 0.954 | 0.578 | 0.084 |
| XGBoost (tuned) | 0.952 | 0.572 | 0.085 |
| RandomForest (tuned) | 0.941 | 0.543 | 0.089 |
| LogisticRegression | 0.913 | 0.492 | 0.095 |

FINAL MODEL: LightGBM with Optuna best parameters: n_estimators=749, max_depth=4, learning_rate=0.0694, subsample=0.963, colsample_bytree=0.934, min_child_samples=86, reg_alpha=3.98, reg_lambda=6.05

PREDICTIONS
- Test set (6,000 rows) predictions generated using final LightGBM model
- Output: outputs/predictions.csv with CustomerID and Churn probability
- Mean churn probability: 17.22%; 15.7% of test customers have P(churn) > 0.5
- BillingSyncFlag S2/S3 rows excluded from production prediction logic

KEY RECOMMENDATIONS
1. Reconsider RetentionCampaign — treatment group churns more; investigate why
2. Use support wait time as a key feature in monitoring/alerting
3. Address UserRating missingness — impute or flag as its own category
4. Exclude BillingSyncFlag S2/S3 from real-time predictions (data leakage)
5. Consider tier-specific models (Premium vs Basic may need different approaches)