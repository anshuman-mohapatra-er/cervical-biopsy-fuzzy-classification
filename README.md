# Cervical Biopsy Classification Using Fuzzy Features

[Read the report](docs/report/main.pdf) · [View the slides](docs/presentation/main.pdf) · [Explore aggregate results](results/phase5.csv)

Can questionnaire responses help rank records with a positive cervical biopsy result? Our study compares ways to handle missing answers and measures how much the ranking depends on who answered a particular question.

The UCI dataset contained 858 rows. Removing 23 exact duplicates left **835 records, including 54 positive biopsies**. A classifier that always predicts negative would reach 93.5% accuracy while missing every positive. We therefore evaluate ranking, precision and probability error.

## What we found

Mean scores across 20 repeats of stratified five-fold validation, taken from the project report.

| Model | ROC-AUC ↑ | Average precision ↑ | Brier score ↓ |
| --- | ---: | ---: | ---: |
| Median and mode baseline | 0.6250 | 0.1196 | 0.06031 |
| RF42 | 0.6554 | 0.1434 | 0.05920 |
| RF45 | 0.6590 | 0.1381 | 0.05945 |
| Shallow gradient boosting | 0.6625 | 0.1279 | 0.05916 |
| Bayesian fuzzy model with intercept calibration (C5) | 0.6681 | 0.1437 | 0.05916 |

**Missing answers changed the comparison.** All 103 records missing hormonal contraception history had negative biopsy labels. Evaluating the same RF45 predictions on the other 732 records reduced AUC from 0.6590 to 0.6147. Local recording practices may influence performance.

## How it works

1. Estimate unanswered fields using training records only. Exclude diagnosis fields and the three screening results from the predictors.
2. Convert each of 11 numerical variables to three Gaussian membership scores centred on the training set's 20th, 50th and 80th percentiles.
3. Add nine binary fields to obtain 42 features. RF45 also flags unanswered smoking, hormonal contraception and IUD questions. Random forests estimate missing values and regularized logistic regression predicts the biopsy label.
4. Pool held-out predictions within each repeat, then average the resulting metrics across repeats.

## Run locally

Use Python 3.12 in a virtual environment. Download the [original UCI ZIP](https://archive.ics.uci.edu/static/public/383/cervical+cancer+risk+factors.zip) and save it as data/uci.zip. The script also accepts the original CSV. Keep the dataset local.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py data/uci.zip
```

The default run performs one five-fold repeat. These longer runs use different settings.

```bash
# Full cohort, core models
python benchmark.py data/uci.zip --repeats 20
# Train and test only on documented contraception histories
python benchmark.py data/uci.zip --restricted --repeats 20
# Include Bayesian calibration and Pearson similarity
python benchmark.py data/uci.zip --extended --repeats 4
```

The extended run uses additional three-fold fits inside each training split. The original forest-based Pearson experiment used four repeats, while the reported calibration results used 20. Use --extended --repeats 20 for the latter. The imputer stops after at most three rounds and may issue convergence warnings.

The script adapts the team's research notebook and Pearson experiment to run without private prediction archives. It prints aggregate scores. The included CSV contains historical Phase 5 metrics. The report also covers additional experiments, bootstrap intervals and decision curves outside this script. Regenerated splits and software versions can change results.

## Data and limits

Fernandes, Cardoso and Fernandes (2017). [Cervical Cancer (Risk Factors)](https://doi.org/10.24432/C5Z310), UCI Machine Learning Repository.

The target is a recorded biopsy outcome. These single-site results do not establish future cancer risk, causal effects or clinical usefulness. The project has no external validation. Raw questionnaires and record-level predictions are excluded.

## Group 9

Anshuman Mohapatra · Shiv Narayan Mishra · Kabir Ananta Behera · Sitikanta Behera

Supervised by Dr. Avinash Samantra, ITER, Siksha 'O' Anusandhan, Bhubaneswar, India.

The [report source](docs/report/main.tex) and [Beamer source](docs/presentation/main.tex) each include a local university logo. Run pdfLaTeX twice in the relevant directory to update references.
