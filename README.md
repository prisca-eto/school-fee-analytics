# School Fee Payment Analytics: Data Pipeline, SQL Analysis and Late-Payment Prediction

> **Synthetic data notice:** All school, student, invoice and payment records in this project are synthetically generated. The dataset represents 12 fictional schools and uses anonymous student IDs; it contains no real school or personal records. The simulation is documented in `src/generate_data.py`. Findings therefore demonstrate the analytical workflow and modelling approach, not the payment behaviour of actual schools.

This end-to-end project takes simulated school-fee exports through data cleaning and validation, relational database creation, SQL analysis, exploratory data analysis, an Excel dashboard and machine-learning experiments to identify invoices at higher risk of late payment.

## Project objectives

- Clean and validate inconsistent school-fee, student, invoice and payment records.
- Analyse fee collection performance and payment timing using SQL.
- Explore patterns associated with late payments.
- Build an interactive Excel dashboard for reviewing collection performance.
- Compare classification models for identifying potentially late-paid invoices.
- Document the workflow, results and limitations so the analysis can be reviewed and reproduced.

## Tools and technologies

| Tool / technology | How it is used |
|---|---|
| Python | Data generation, cleaning, validation, analysis and modelling |
| Pandas and NumPy | Data manipulation and feature preparation |
| SQLite and SQL | Relational database, views and analytical queries |
| scikit-learn | Classification models and model evaluation |
| Matplotlib | Exploratory and model evaluation charts |
| Microsoft Excel | Interactive school-fee analytics dashboard |

## Project workflow

```mermaid
flowchart TD
    A[Generate synthetic raw data] --> B[Clean and validate data]
    B --> C[Build SQLite database]
    C --> D[Run SQL analysis]
    B --> E[Exploratory data analysis]
    B --> F[Prepare modelling features]
    F --> G[Train and evaluate models]
    D --> H[Analytical outputs]
    E --> H
    G --> H
    H --> I[Excel dashboard and reports]
```

The main workflow is orchestrated by `run_all.py`. Individual scripts are available in `src/` for each stage.

## Dataset overview

The simulated dataset contains four main tables:

| Table | Records |
|---|---:|
| Schools | 12 |
| Students | 3,317 |
| Invoices | 18,372 |
| Payments | 20,391 |

The data covers six academic terms across the 2023/24 and 2024/25 sessions.

The raw files deliberately include data-quality issues commonly encountered in exported business records, such as:

- Dates represented in different formats.
- Currency amounts stored as text with different prefixes and separators.
- Inconsistent school, class, term and payment-method labels.
- Duplicate invoices and payments.
- Payments that do not match an existing invoice.
- Missing or negative invoice amounts.
- Invalid date relationships and impossible payment dates.

The cleaning workflow records detected issues and applies validation checks. See `reports/data_quality_report.csv` for the generated data-quality summary.

**Late-payment definition:** An invoice is classified as late if it is fully paid more than 14 days after its due date, or remains not fully paid at the extract date. The project excludes invoices with unreliable target labels from model training and testing.

## SQL analysis

The SQL scripts create the database structure, define an invoice-feature view and answer seven analytical questions:

1. Collection summary by school.
2. Payment timing buckets.
3. Monthly collections and running totals.
4. School late-payment-rate ranking.
5. Concentration of late payments.
6. Repeat late payers.
7. Whether payment history is associated with late payment.

The queries use SQL joins, aggregations, common table expressions and window functions. The query outputs are included in `reports/sql/`.

The main schema and feature view are in `sql/`. A PostgreSQL schema is also provided in `sql/postgres/`; the analysis queries and project workflow were run using SQLite, not a live PostgreSQL server.

## Exploratory analysis and findings

The exploratory analysis examines collection performance, payment timing and patterns associated with late payment.

Selected findings from the simulated dataset include:

- 51.5% of invoices were paid on or before the due date.
- 32.4% were paid within the 14-day grace period.
- 9.2% were paid 15–30 days late.
- 5.2% were paid 31–60 days late.
- 1.0% were paid 61 or more days late.
- 0.7% were not fully paid.
- The late-payment rate increased across groups of students with more previous late invoices.
- The 20% of students with the most late invoices accounted for 60% of late invoices.

These results describe the simulated data only. The charts are available in `reports/figures/`.

![Exploratory data analysis overview](reports/figures/eda_overview.png)

## Excel dashboard

The project includes an interactive Excel workbook:

**`reports/school_fee_dashboard.xlsx`**

The workbook contains:
- A dashboard with school and level-group filters.
- Key performance indicators for invoices, billed amounts, collected amounts and payment performance.
- A school summary for comparing collection outcomes.
- Cleaned invoice-level data used by the report.
- Data-quality information.
- Model results.

The dashboard is generated by `src/build_excel_report.py`.

## Predictive modelling

The modelling work investigates whether invoice, student, school and historical payment information can help identify invoices at higher risk of late payment.

The project compares four classification approaches:

- Logistic Regression with class weights.
- Logistic Regression with random oversampling during model fitting.
- Random Forest.
- Gradient Boosting.

The evaluation uses a time-based holdout: earlier academic terms are used for training and validation, while the final term is held out for testing. The models are compared using metrics that include ROC-AUC, PR-AUC, precision and recall. Because late payments are the minority class, PR-AUC and recall are particularly useful alongside the other metrics.

### Selected model results

The selected model was Logistic Regression with class weights.

| Metric | Test result |
|---|---:|
| ROC-AUC | 0.633 |
| PR-AUC | 0.302 |
| Precision | 0.245 |
| Recall | 0.583 |

The test-term late-payment base rate was 0.177. The model therefore performed better than the base-rate baseline on the reported ranking metrics, but its predictive performance is modest. It should be treated as an analytical demonstration, not a production-ready payment-risk system.

Additional evaluation outputs, including model comparisons, feature importance, calibration and leakage demonstrations, are included in `reports/`.

### Modelling caveats

- The dataset is synthetic, and model performance on it should not be assumed to generalise to real schools.
- The 61 invoices with unreliable target labels are excluded from model training and testing. They are currently still represented in students' historical invoice records used to construct history features; this is a limitation to address before treating the model results as final.
- Class weighting can affect the interpretation of predicted scores. The scores should not automatically be interpreted as calibrated real-world probabilities.
- The available features are limited to invoice, student, school and payment-history attributes. Other potentially relevant information, such as household circumstances, reminder activity and school-calendar factors, is not represented.
- The model is not intended to determine access to education or school services. At most, a future validated system could help prioritise payment reminders, with appropriate human review.

## Repository structure

```text
school-fee-analytics/
├── README.md
├── requirements.txt
├── run_all.py
├── LICENSE
├── .gitignore
├── data/
│   └── raw/
│       ├── raw_invoices.csv
│       ├── raw_payments.csv
│       ├── raw_students.csv
│       └── raw_schools.csv
├── src/
│   ├── config.py
│   ├── generate_data.py
│   ├── clean_data.py
│   ├── build_database.py
│   ├── run_queries.py
│   ├── eda.py
│   ├── features.py
│   ├── modeling.py
│   ├── train_model.py
│   ├── leakage_demo.py
│   └── build_excel_report.py
├── sql/
│   ├── schema.sql
│   ├── views/
│   │   └── v_invoice_features.sql
│   ├── queries/
│   │   ├── 01_collection_summary_by_school.sql
│   │   ├── 02_payment_timing_buckets.sql
│   │   ├── 03_monthly_collections_running_total.sql
│   │   ├── 04_school_late_rate_ranking.sql
│   │   ├── 05_late_payment_concentration.sql
│   │   ├── 06_repeat_late_payers.sql
│   │   └── 07_does_history_predict_lateness.sql
│   └── postgres/
│       └── schema_postgres.sql
├── reports/
│   ├── school_fee_dashboard.xlsx
│   ├── data_quality_report.csv
│   ├── model_comparison.csv
│   ├── final_model_metrics.json
│   ├── permutation_importance.csv
│   ├── logistic_odds_ratios.csv
│   ├── leakage_demo.csv
│   ├── figures/
│   │   ├── eda_overview.png
│   │   ├── model_comparison.png
│   │   ├── confusion_matrix.png
│   │   ├── roc_pr_curves.png
│   │   ├── calibration.png
│   │   ├── gains_chart.png
│   │   ├── permutation_importance.png
│   │   └── leakage_demo.png
│   └── sql/
│       ├── 01_collection_summary_by_school.csv
│       ├── 02_payment_timing_buckets.csv
│       ├── 03_monthly_collections_running_total.csv
│       ├── 04_school_late_rate_ranking.csv
│       ├── 05_late_payment_concentration.csv
│       ├── 06_repeat_late_payers.csv
│       └── 07_does_history_predict_lateness.csv
├── models/
│   └── model_card.json
└── tests/
    └── test_pipeline.py
```

Generated intermediate files, such as cleaned datasets and the SQLite database, are recreated by the pipeline and are not required as committed source files.

## How to run the project

### 1. Clone the repository

```bash
git clone https://github.com/prisca-eto/school-fee-analytics.git
cd school-fee-analytics
```

Replace `prisca-eto` with your GitHub username.

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the pipeline

```bash
python run_all.py
```

The scripts can also be run individually. The pipeline generates cleaned data, builds the SQLite database, runs the SQL and analysis workflows, trains and evaluates models, and creates the Excel report.

### 5. Run the tests

```bash
python -m unittest discover -s tests -v
```

## Limitations and responsible use

- **Synthetic data:** The dataset is simulated. Findings are not evidence about actual schools, students or families.
- **Model performance:** The selected model has modest predictive performance and requires further validation before any real-world use.
- **Historical-label limitation:** Unreliable historical labels are still included in the history features, as described in the modelling caveats.
- **SQL dialects:** The workflow was executed with SQLite. The PostgreSQL schema is included as a reference but has not been validated on a PostgreSQL server.
- **No completed Power BI dashboard:** The submitted project deliverable is the Excel dashboard; a Power BI implementation is not included.
- **Responsible use:** The model must not be used to deny a student admission, education, access to services or other opportunities.

## AI assistance

Claude was used as a supporting AI assistant during development for technical guidance, troubleshooting and refinement. The project implementation, analytical approach and outputs were reviewed by the developer.

## Future improvements

Potential extensions include excluding unreliable historical labels from history features, further validating the modelling pipeline, probability calibration, richer behavioural features, model explainability and a simple interface for reviewing invoices flagged for follow-up.
