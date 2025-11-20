# AI Development Workflow Assignment – Project Summary

**Overview:**
This repository contains the complete work done for the *AI Development Workflow Assignment* as part of the *AI for Software Engineering* course. The project demonstrates the application of the AI development lifecycle from **problem definition to deployment**, including ethical considerations, evaluation, and monitoring. A hospital readmission prediction case study is used to illustrate the workflow.

---

**Work Completed:**

1. **Problem Definition:**

   * Defined the AI problem: *predicting patient readmission within 30 days of discharge*.
   * Identified objectives: accurate prediction, interpretable results, minimizing false negatives.
   * Stakeholders: clinicians, hospital administration, patients.
   * KPI defined: Area Under Precision-Recall Curve (AUPRC).

2. **Data Collection & Preprocessing:**

   * Data sources identified: EHR, demographics, hospital operational data.
   * Potential bias addressed: socioeconomic bias, missing data.
   * Preprocessing pipeline created: missing data handling, feature engineering, encoding, scaling, train/validation/test splits.

3. **Model Development:**

   * Model selected: **LightGBM ensemble** with explainability via SHAP.
   * Hyperparameters tuned: learning rate, max depth.
   * Confusion matrix calculated (hypothetical example): precision 45%, recall 75%.

4. **Evaluation & Deployment:**

   * Metrics selected: Precision, Recall, F1-score.
   * Concept drift explained and monitoring strategy proposed.
   * Deployment plan outlined: containerized FastAPI service, integration with EHR, logging, compliance with HIPAA.

5. **Critical Thinking:**

   * Ethical and bias considerations analyzed.
   * Trade-offs between model interpretability and accuracy discussed.
   * Strategies proposed for limited computational resources and overfitting.

6. **Reflection & Workflow Diagram:**

   * Challenges noted: balancing accuracy, fairness, and interpretability.
   * Improvements suggested: richer data, prospective validation, clinician feedback loop.
   * AI workflow diagram provided (ASCII/text version included).

7. **Code & Scripts:**

   * Well-commented scripts included for:

     * Synthetic data generation (`generate_synthetic_data.py`)
     * Preprocessing (`data_preprocessing.py`)
     * Model training (`model_training.py`)
     * Evaluation (`evaluation.py`)
     * Deployment (`simple_api.py`)

---

**Repository Structure:**

```
ai_assignment_repo/
├─ AI_Development_Workflow_Assignment_Full.pdf
├─ README.md
├─ workflow_diagram.txt
├─ code/
│   ├─ generate_synthetic_data.py
│   ├─ data_preprocessing.py
│   ├─ model_training.py
│   ├─ evaluation.py
│   ├─ simple_api.py
│   └─ requirements.txt
```

**Author:**
Omope Elizabeth – PLP Academy

**References:**

1. T. Chen & C. Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016
2. S. Lundberg & S.-I. Lee, *A Unified Approach to Interpreting Model Predictions*, NIPS 2017
3. CRISP-DM: *Standard Process Model for Data Mining*
4. HIPAA Security Rule – *Health Insurance Portability and Accountability Act*

---

