# Home Loan Default Risk Prediction
Predict whether a Home Credit applicant will default, using 7 linked tables (2.66 GB), and identify the factors and customer segments linked to default.

Results
	
Final model	LightGBM, 395 features
Hold-out AUC	0.7930 (95% bootstrap interval 0.785 to 0.800)
Hold-out PR-AUC	0.2974 (a random model scores 0.081)
Without gender	AUC 0.7919, PR-AUC 0.2944

The model's scores are close to calibrated, and it ranks customers well:

Risk band	Customers	Default rate	Share of all defaults
Low	45.8%	2.1%	11.8%
Medium	30.0%	6.6%	24.4%
High	14.8%	14.2%	26.1%
Very high	9.4%	32.5%	37.6%

Top factors Risk bands

Approach
EDA on the application table. Found and fixed a placeholder (365243 days, "no employment date") affecting 18% of rows; separated "missing because not applicable" (no car) from "missing because unknown"; analysed default rates by age, income type, education and gender.
Aggregated the 6 history tables to one row per customer, including last-12-month versions. The largest table has 27.3 million rows; each was processed on a 16 GB laptop by setting data types at read time and caching results as Parquet.
Engineered features: a HAS_ flag per table (no history carries signal, in different directions for different tables), ratio features, and summaries of the three external credit scores.
Compared models (logistic regression, decision tree, random forest, LightGBM, XGBoost) with stratified 5-fold cross-validation, ran an ablation study per data source, and tuned LightGBM with a random search confirmed by 5-fold CV.
Evaluated once on a 15% hold-out, explained the model with feature contributions, built four risk-band segments, and checked fairness by gender.
Model comparison (5-fold CV, same folds)
Model	AUC	PR-AUC	Train time
Decision tree (depth 6)	0.7251	0.1979	3.7 min
Random forest	0.7633	0.2460	14.8 min
Logistic regression (+ categoricals)	0.7762	0.2595	3.6 min
LightGBM (395 features)	0.7911	0.2838	7.3 min
XGBoost	0.7917	0.2839	66.0 min
LightGBM tuned	0.7921	0.2850	12.8 min

LightGBM was chosen: XGBoost and tuning gained 0.0006 and 0.0010 AUC, within the fold-to-fold noise of about 0.003, at a much higher training cost for XGBoost.

Key findings
External credit scores carry about a quarter of the model's total gain; EXT_MEAN, a feature built here, is the strongest single factor.
The history tables added about +0.022 AUC over the application table alone.
Recent behaviour (last 12 months) beat full history in the installments, POS and credit card tables.
Loan size does not separate risky from safe customers; the customer's profile and repayment behaviour do.
Removing gender from the model costs about 0.001 AUC, but the gap between men and women remains because other features act as proxies, so a full fairness and legal review is needed before any real use.
Reproduce
Download the dataset (link in the project brief) and put the 7 CSV files in data/.
pip install -r requirements.txt
Open notebooks/01_home_loan_default.ipynb and run top to bottom. It takes about 3 hours on a 16 GB laptop; XGBoost alone is about 66 minutes.

The outputs stored in the notebook are from the original interactive runs.

Repository
notebooks/01_home_loan_default.ipynb   full analysis: EDA, features, models, reports
reports/                               model results, ablation, tuning, deciles, segments (CSV)
reports/figures/                       charts used in the notebook and this README
models/                                trained LightGBM models (with and without gender)
Limitations
Cost ratios used for thresholds (3x, 5x, 10x) are assumptions, not real bank figures.
CV scores use early stopping on the validation fold and are slightly optimistic; the hold-out figure is the unbiased one.
Factors, segments and thresholds use the model that includes gender.
Credit-card feature correlations cover only the 28% of customers who have a card.
