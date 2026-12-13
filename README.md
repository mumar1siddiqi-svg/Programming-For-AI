# Early-Warning System for Student Academic Risk

**Programming for Artificial Intelligence (PFAI) — Final Minor Assignment (Fall 2026)**

| Field | Details |
|---|---|
| **Name** | Muhammad Umar Siddiqi |
| **ID** | 15959 |
| **Section** | I |
| **University** | City University of Science & Information Technology (CUSIT), Peshawar |
| **Repository** | [https://github.com/mumar1siddiqi-svg/Programming-For-AI](https://github.com/mumar1siddiqi-svg/Programming-For-AI) |

## Overview

This project implements an early-warning machine learning workflow to predict whether a student is likely to **Pass** or **Fail** a course early enough for academic support interventions.

## Project Structure

- `generate_dataset.py` — Script used to generate the synthetic 300-record dataset with a fixed random seed and realistic missing values (~4.3% in four columns).
- `student_risk_data.csv` — Synthetic dataset (300 student records, 5 numeric features, binary `final_result` target, no personal information).
- `student_risk_notebook.ipynb` — Main Jupyter notebook covering data exploration, preprocessing pipelines, Decision Tree and Logistic Regression comparison, evaluation, pattern/limitation analysis, and recommendations.
- `git_log.txt` — Exported Git commit history for assignment submission.

## Key Results

- **Split:** 80% train (240) / 20% test (60), stratified (`random_state=42`)
- **Models Compared:** Decision Tree (`max_depth=4`, `min_samples_leaf=5`) vs. Logistic Regression (with median imputation and standard scaling)
- **Selected Model:** **Logistic Regression** (Accuracy: `0.833`, Precision: `0.778`, Recall: `0.840`, F1-score: `0.808`, Mean 5-fold CV F1: `0.845`)
