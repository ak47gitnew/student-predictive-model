# 🔮 Bhavishya — Predicting Student Performance & Socio-Economic Impact
### End-to-End Data Science Project Roadmap
> *Bhavishya (भविष्य) — Future. A model that predicts the future of a student's academic outcome.*

---

## For the Reader: Web Dev → Data Science

You already know how to build systems. Data Science is not a reinvention — it's a different domain using the same engineering discipline. Here's how the mental models map:

| Web Development | Data Science |
|---|---|
| Sanitizing & validating form inputs | Data cleaning |
| A REST API response schema | A DataFrame schema |
| Console logs & network monitoring | EDA & visualization |
| A/B testing a feature | Model evaluation & comparison |
| Express/Django middleware chain | `sklearn` Pipeline |
| Deploying a Node/Python API | Deploying an ML model via FastAPI |
| `npm install` / `pip install` | `requirements.txt` + virtual environment |
| Docker container for your backend | Docker container for your ML model |

The tools differ. The thinking is the same.

---

## Project Overview

**Title:** Bhavishya — Predicting Student Performance and Socio-Economic Impact

**Goal:** Develop an end-to-end data science pipeline to analyze and predict student exam scores based on demographic and preparatory factors. This project serves as a comprehensive portfolio piece covering the full lifecycle — from raw data cleaning to a containerized, deployable API.

**Dataset:** [Students Performance in Exams — Kaggle](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)
1,000 records of high school students' marks in Math, Reading, and Writing, alongside demographic features: gender, race/ethnicity, parental education level, lunch type, and test preparation course completion.

---

## Project Structure

```
bhavishya/
│
├── data/
│   ├── raw/                        # Original Kaggle CSV — never modify
│   └── processed/                  # Cleaned, feature-engineered data
│
├── notebooks/
│   ├── 01_data_foundations.ipynb   # Milestone 1
│   ├── 02_eda_visualization.ipynb  # Milestone 2
│   └── 03_modeling.ipynb           # Milestone 3
│
├── src/
│   ├── __init__.py
│   ├── ingest.py                   # Data loading & schema validation
│   ├── clean.py                    # Cleaning pipeline
│   ├── features.py                 # Feature engineering & encoding
│   ├── train.py                    # Model training & serialization
│   ├── evaluate.py                 # Metrics & reporting
│   └── predict.py                  # Inference entry point
│
├── models/
│   └── bhavishya_model.pkl         # Serialized trained model
│
├── reports/
│   └── figures/                    # All saved plots
│
├── app/
│   └── main.py                     # FastAPI inference endpoint
│
├── Dockerfile
├── requirements.txt
├── README.md
└── BHAVISHYA_PROJECT_PLAN.md       # This file
```

---

## Milestone 1 — Beginner: Data Foundations
**Tools:** NumPy, Pandas
**Estimated Time:** 1–2 days

### 1.1 Environment Setup

```bash
# Initialize Git repo
git init bhavishya && cd bhavishya

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate          # Mac/Linux
venv\Scripts\activate             # Windows

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn \
            xgboost fastapi uvicorn joblib jupyter

pip freeze > requirements.txt
```

> **Web dev analogy:** This is your `git init` + `npm init` + `npm install` step. The `venv` is your `node_modules` — isolated, project-scoped, not committed to Git.

### 1.2 Data Ingestion

- [ ] Download dataset from Kaggle: `kaggle datasets download -d spscientist/students-performance-in-exams`
- [ ] Load into a Pandas DataFrame:
  ```python
  import pandas as pd
  df = pd.read_csv('data/raw/StudentsPerformance.csv')
  ```
- [ ] Inspect structure:
  ```python
  df.head()        # First 5 rows — your "console.log" for data
  df.info()        # Dtypes and null counts — your schema validator
  df.describe()    # Statistical summary — mean, std, min, max, quartiles
  ```
- [ ] Verify: 1,000 rows × 8 columns. No surprises.

### 1.3 Data Cleaning

- [ ] Check for missing values: `df.isnull().sum()`
- [ ] Check for duplicates: `df.duplicated().sum()`
- [ ] Standardize column names (snake_case, no spaces):
  ```python
  df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
  ```
- [ ] Identify outliers using NumPy-based thresholds (IQR method):
  ```python
  import numpy as np

  for col in ['math_score', 'reading_score', 'writing_score']:
      Q1 = np.percentile(df[col], 25)
      Q3 = np.percentile(df[col], 75)
      IQR = Q3 - Q1
      lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
      outliers = df[(df[col] < lower) | (df[col] > upper)]
      print(f"{col}: {len(outliers)} outliers")
  ```
- [ ] Convert categorical columns to numerical for initial analysis:
  ```python
  df['gender_encoded'] = (df['gender'] == 'female').astype(int)
  df['lunch_encoded'] = (df['lunch'] == 'standard').astype(int)
  ```
  > **Note:** This is a quick encoding for statistical exploration only. The modeling pipeline (Milestone 3) will handle encoding properly via `ColumnTransformer`.

### 1.4 Basic Statistical Analysis (NumPy)

- [ ] Compute descriptive stats per demographic group:
  ```python
  # Mean scores by gender
  for gender in df['gender'].unique():
      subset = df[df['gender'] == gender]
      print(f"{gender} | Math: {np.mean(subset['math_score']):.2f} | "
            f"Reading: {np.mean(subset['reading_score']):.2f} | "
            f"Writing: {np.mean(subset['writing_score']):.2f}")
  ```
- [ ] Calculate variance to understand score spread: `np.var(df['math_score'])`
- [ ] Compute raw correlation matrix: `np.corrcoef(df[['math_score','reading_score','writing_score']].T)`
- [ ] Compare mean scores across `parental_level_of_education` groups using `.groupby()`

### 1.5 Deliverable

`notebooks/01_data_foundations.ipynb` — fully documented, with markdown cells explaining every step as if writing a technical blog post.

---

## Milestone 2 — Intermediate: EDA & Visual Storytelling
**Tools:** Matplotlib, Seaborn, Pandas
**Estimated Time:** 2–3 days

### 2.1 Univariate Analysis

- [ ] Plot histograms of `math_score`, `reading_score`, `writing_score`:
  ```python
  import matplotlib.pyplot as plt
  import seaborn as sns

  fig, axes = plt.subplots(1, 3, figsize=(15, 4))
  for ax, col in zip(axes, ['math_score', 'reading_score', 'writing_score']):
      ax.hist(df[col], bins=20, edgecolor='black')
      ax.set_title(f'Distribution of {col}')
  plt.tight_layout()
  plt.savefig('reports/figures/score_distributions.png', dpi=150)
  ```
  **Question to answer:** Are scores normally distributed? Is there a floor/ceiling effect?

- [ ] KDE plots: Overlay male vs. female distributions with `sns.kdeplot()`

### 2.2 Bivariate Analysis

- [ ] **Correlation Heatmap** — find which subjects co-move:
  ```python
  corr = df[['math_score', 'reading_score', 'writing_score']].corr()
  sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
  plt.savefig('reports/figures/correlation_heatmap.png', dpi=150)
  ```

- [ ] **Parental Education Impact** — bar plots of mean scores by education level:
  ```python
  edu_order = ["some high school", "high school", "some college",
               "associate's degree", "bachelor's degree", "master's degree"]
  avg_by_edu = df.groupby('parental_level_of_education')[
      ['math_score','reading_score','writing_score']
  ].mean().reindex(edu_order)

  avg_by_edu.plot(kind='bar', figsize=(12, 5))
  plt.title("Average Score by Parental Education Level")
  plt.savefig('reports/figures/parental_edu_impact.png', dpi=150)
  ```
  **Question to answer:** Is there a monotonic relationship between parent education and scores?

- [ ] Box plots: Score distributions by `lunch` type and `test_preparation_course`
- [ ] Scatter plots: `math_score` vs. `reading_score`, colored by `gender`

### 2.3 Feature Engineering

- [ ] Create composite score columns:
  ```python
  df['total_score'] = df['math_score'] + df['reading_score'] + df['writing_score']
  df['average_score'] = df['total_score'] / 3
  ```

- [ ] Define the target variable (Pass/Fail):
  ```python
  # Threshold: 40 marks average = minimum passing standard
  df['passed'] = (df['average_score'] >= 40).astype(int)

  print(df['passed'].value_counts())
  print(f"Pass rate: {df['passed'].mean():.1%}")
  ```

- [ ] Check class balance — if severely imbalanced (< 20% minority), flag for handling in Milestone 3

- [ ] Save processed dataset: `df.to_csv('data/processed/students_clean.csv', index=False)`

### 2.4 Key Plots to Produce

| Plot | File | Insight |
|---|---|---|
| Score histograms | `score_distributions.png` | Normality check |
| Correlation heatmap | `correlation_heatmap.png` | Subject co-movement |
| Parental education bar | `parental_edu_impact.png` | Socio-economic signal |
| Box plots by lunch type | `lunch_boxplots.png` | Proxy for income level |
| Test prep impact | `prep_course_impact.png` | Does preparation matter? |
| Pass/Fail class balance | `class_balance.png` | Target distribution |

### 2.5 Deliverable

`notebooks/02_eda_visualization.ipynb` — every plot followed by a markdown cell with 2–3 sentences interpreting the chart and its implication for modeling.

---

## Milestone 3 — Advanced: Predictive Modeling
**Tools:** scikit-learn, XGBoost
**Estimated Time:** 3–4 days

### 3.1 Preprocessing Pipeline

Use `ColumnTransformer` to handle different column types cleanly:

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

categorical_features = ['gender', 'race/ethnicity',
                        'parental_level_of_education',
                        'lunch', 'test_preparation_course']
numerical_features = ['math_score', 'reading_score', 'writing_score']
# Note: for classification, exclude score columns if predicting pass/fail
# from features available before the exam. For regression, include them.

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numerical_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
])
```

> **Web dev analogy:** `ColumnTransformer` is a middleware router — different request types (numeric vs. categorical columns) get routed to different handlers before being merged into a unified output.

### 3.2 Model Selection

Train and compare three models with a consistent `Pipeline` wrapper:

```python
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost':             XGBClassifier(eval_metric='logloss', random_state=42)
}

for name, model in models.items():
    pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])
    pipe.fit(X_train, y_train)
    # evaluate ...
```

**Why these three?**

| Model | Role | Web dev analogy |
|---|---|---|
| Logistic Regression | Interpretable baseline — understand what's driving predictions | A simple `if/else` rule tree |
| Random Forest | Handles non-linearity; gives feature importances | An ensemble of microservices voting |
| XGBoost | State-of-the-art for tabular data; best benchmark | Optimized, production-grade service |

### 3.3 Train/Test Split

```python
from sklearn.model_selection import train_test_split

X = df.drop(columns=['passed', 'total_score', 'average_score'])
y = df['passed']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y  # preserve class ratio
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
```

### 3.4 Model Evaluation

For **classification** (Pass/Fail prediction):

```python
from sklearn.metrics import (accuracy_score, f1_score,
                              roc_auc_score, classification_report,
                              ConfusionMatrixDisplay)

y_pred = pipe.predict(X_test)
y_proba = pipe.predict_proba(X_test)[:, 1]

print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
print(f"F1-Score:  {f1_score(y_test, y_pred):.3f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_proba):.3f}")
print(classification_report(y_test, y_pred))
```

For **regression** (predicting average score directly) using `LinearRegression`:
```python
from sklearn.metrics import mean_absolute_error, r2_score

print(f"MAE:       {mean_absolute_error(y_test, y_pred):.3f}")
print(f"R-squared: {r2_score(y_test, y_pred):.3f}")
```

#### Evaluation Comparison Table (fill in after training)

```
Model                | Accuracy | F1-Score | ROC-AUC
---------------------|----------|----------|--------
Logistic Regression  |          |          |
Random Forest        |          |          |
XGBoost              |          |          |
```

- [ ] Confusion matrix heatmap for each model
- [ ] ROC curves — all three models overlaid on the same axes
- [ ] Feature importance plot for Random Forest and XGBoost

### 3.5 Hyperparameter Tuning

Optimize the best-performing model with `GridSearchCV`:

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'model__n_estimators':    [50, 100, 200],
    'model__max_depth':       [3, 5, None],
    'model__min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(
    best_pipeline, param_grid,
    cv=5, scoring='roc_auc', n_jobs=-1, verbose=1
)
grid_search.fit(X_train, y_train)
print("Best params:", grid_search.best_params_)
print("Best CV ROC-AUC:", grid_search.best_score_)
```

- [ ] Report improvement over un-tuned baseline
- [ ] Re-evaluate tuned model on test set

### 3.6 Save the Model

```python
import joblib
joblib.dump(grid_search.best_estimator_, 'models/bhavishya_model.pkl')
```

### 3.7 Deliverable

`notebooks/03_modeling.ipynb` — includes all evaluation plots, comparison table filled in, and a written conclusion on which model to deploy and why.

---

## Milestone 4 — Professional: Deployment & Documentation
**Tools:** FastAPI, Docker
**Estimated Time:** 2–3 days

> This milestone will feel the most familiar. You're building an API that accepts a JSON payload and returns a prediction — the only new concept is loading a `.pkl` file instead of querying a database.

### 4.1 FastAPI Application

**`app/main.py`**
```python
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Bhavishya API", version="1.0",
              description="Predict student pass/fail from demographic features")

model = joblib.load("models/bhavishya_model.pkl")

class StudentInput(BaseModel):
    gender: str
    race_ethnicity: str
    parental_level_of_education: str
    lunch: str
    test_preparation_course: str

class PredictionOutput(BaseModel):
    passed: bool
    confidence: float
    label: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionOutput)
def predict(student: StudentInput):
    input_df = pd.DataFrame([student.dict()])
    input_df.columns = [c.replace('_', '/') if 'race' in c else c
                        for c in input_df.columns]
    proba = model.predict_proba(input_df)[0][1]
    passed = bool(proba >= 0.5)
    return PredictionOutput(
        passed=passed,
        confidence=round(float(proba), 4),
        label="Pass" if passed else "Fail"
    )
```

Run locally:
```bash
uvicorn app.main:app --reload
# API docs auto-generated at: http://127.0.0.1:8000/docs
```

### 4.2 Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t bhavishya-api .
docker run -p 8000:8000 bhavishya-api

# Test the API
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "female",
    "race_ethnicity": "group B",
    "parental_level_of_education": "bachelor'\''s degree",
    "lunch": "standard",
    "test_preparation_course": "completed"
  }'
```

### 4.3 Checklist

- [ ] Refactor notebook code into `src/` modules (one function per concern)
- [ ] Build and test FastAPI endpoint locally — verify `/docs` UI works
- [ ] Write `requirements.txt` with pinned versions (`pip freeze > requirements.txt`)
- [ ] Write `Dockerfile` and test container end-to-end
- [ ] Add Python `logging` throughout `src/` — replace all `print()` calls
- [ ] Write final `README.md` (see outline below)

### 4.4 Deliverable

A Docker container that accepts a student profile via POST request and returns a pass/fail prediction with confidence score. Demo-ready for portfolio or stakeholder presentation.

---

## 5. Documentation

### README.md Structure

```markdown
# Bhavishya — Student Performance Prediction

## Business Problem
## Quick Start
  - Prerequisites (Python 3.11+, Docker)
  - Installation & Running Locally
  - Running via Docker
## Project Structure
## Dataset & Data Dictionary
## Methodology
  1. Data Cleaning
  2. EDA & Key Findings
  3. Feature Engineering
  4. Modeling & Evaluation
## Results Summary (metrics table + best model)
## API Reference
  - GET /health
  - POST /predict — schema, example request, example response
## Future Work
## License
```

### Data Dictionary

| Column | Type | Values / Range | Description |
|---|---|---|---|
| `gender` | Categorical | male, female | Student gender |
| `race/ethnicity` | Categorical | group A–E | Demographic cohort |
| `parental_level_of_education` | Categorical | 6 levels | Highest parental education |
| `lunch` | Categorical | standard, free/reduced | Socioeconomic proxy (school lunch program) |
| `test_preparation_course` | Categorical | completed, none | Completed pre-exam prep course |
| `math_score` | Integer | 0–100 | Math exam score |
| `reading_score` | Integer | 0–100 | Reading exam score |
| `writing_score` | Integer | 0–100 | Writing exam score |
| `total_score` *(engineered)* | Integer | 0–300 | Sum of all three scores |
| `average_score` *(engineered)* | Float | 0–100 | Mean of three scores |
| `passed` *(target)* | Binary | 0, 1 | 1 if `average_score` ≥ 40 |

---

## 6. Timeline

| Week | Milestone | Outcome |
|---|---|---|
| Week 1 | Milestone 1: Data Foundations | Clean dataset, stats summary notebook |
| Week 2 | Milestone 2: EDA & Visualization | 6+ plots, engineered features, processed CSV |
| Week 3–4 | Milestone 3: Modeling | Trained model, evaluation report, `.pkl` file |
| Week 5 | Milestone 4: Deployment | Running FastAPI + Docker container |

---

## 7. Future Work

- **Expand data:** Add attendance records, behavioral signals, and time-series data per term
- **React dashboard:** Build a teacher-facing UI using your existing web dev skills — POST to `/predict` and visualize results in a React app
- **SHAP explainability:** Per-student feature attribution so educators understand *why* a student is flagged
- **Model retraining pipeline:** Automate retraining when new student data is available (CI/CD for ML)
- **Multi-school deployment:** Multi-tenant API with school-specific model fine-tuning

---

## 8. Resources

| Resource | Link |
|---|---|
| Kaggle Dataset | https://www.kaggle.com/datasets/spscientist/students-performance-in-exams |
| Pandas Docs | https://pandas.pydata.org/docs/ |
| Scikit-learn User Guide | https://scikit-learn.org/stable/user_guide.html |
| FastAPI Docs | https://fastapi.tiangolo.com/ |
| XGBoost Docs | https://xgboost.readthedocs.io/ |
| Docker Getting Started | https://docs.docker.com/get-started/ |

---

*Bhavishya — from raw data to a deployed prediction, one milestone at a time.*
