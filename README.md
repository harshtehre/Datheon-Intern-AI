# Internship Machine Learning Tasks

Three machine learning projects done as part of my internship. Each task has its own folder with a Jupyter Notebook and the dataset it uses.

| Task | Folder | Models | Main result |
|---|---|---|---|
| 1. Multi-Class Classification (Iris) | `Task1_Iris_Classification` | Logistic Regression, Decision Tree | 93.3% accuracy for both models |
| 2. Customer Churn Prediction (Telco) | `Task2_Customer_Churn_Classifier` | Random Forest, XGBoost (with SMOTE) | ROC-AUC 0.838 (RF) and 0.846 (XGBoost) |
| 3. NLP Sentiment Classification | `Task3_NLP_Sentiment_Classification` | Multinomial Naive Bayes, Logistic Regression (TF-IDF) | 80.8% (NB) and 84.3% (LR) accuracy |

## Task details

**Task 1 - Iris:** StandardScaler, 80/20 split, pairplots, confusion matrix heatmaps and decision boundary plots.

**Task 2 - Churn:** Cleaning `TotalCharges`, OneHotEncoder, SMOTE inside the pipeline, 5-fold cross-validation, ROC curve, confusion matrix and top 10 feature importances.

**Task 3 - Sentiment:** Text cleaning (stopwords, lemmatization), TF-IDF with 5000 features, model comparison and a `predict_sentiment()` function to test custom phrases. Trained on the NLTK movie reviews corpus because the given `sentiment_reviews.csv` has only 10 rows; the given file is used as an extra test.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

Open the notebook inside a task folder and run all cells. Keep the CSV file in the same folder as the notebook. Task 3 downloads some NLTK data the first time it runs, so it needs internet.
