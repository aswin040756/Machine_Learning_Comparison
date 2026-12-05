# Machine Learning II – Classification & Model Evaluation

## Project Description

This project implements a student Pass/Fail classification system using Machine Learning.

Three classification algorithms are trained and compared:
1. Logistic Regression
2. Decision Tree
3. Random Forest

## Dataset

File: `dataset/students.csv`

Features:
- Attendance
- Study Hours
- Previous Marks
- Assignments

Target:
- Pass
- Fail

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Machine Learning Concepts

- Classification
- Logistic Regression
- Decision Tree
- Random Forest
- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1-score
- Cross-validation
- GridSearchCV
- Hyperparameter Tuning

## Project Execution

### 1. Create virtual environment

```bash
python -m venv venv
```

### 2. Activate environment

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run project

```bash
python src/main.py
```

## Evaluation

All three models are compared using:
- Accuracy
- Precision
- Recall
- F1-score

GridSearchCV with 5-fold cross-validation is used for hyperparameter tuning.

The best model is selected based on its F1-score.

## Output Files

- model_comparison.csv
- classification_report.csv
- confusion_matrix.png
- metrics_comparison.png
- best_model.txt

## Result

Successfully trained and evaluated three classification models and compared their performance to identify the best-performing classifier.