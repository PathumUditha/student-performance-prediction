# Student Performance Prediction System

This project is a machine learning-based Student Performance Prediction System developed for the Advanced Machine Learning module.

The system predicts whether a student is likely to Pass or be At Risk based on academic, demographic, family, and learning-related information.

## Project Overview

The main aim of this system is to support early academic risk identification. The model uses student-related features such as study time, previous failures, absences, family support, internet access, and previous grades to predict student performance status.

## Machine Learning Task

This is a supervised classification task.

Target variable:

- 1 = Pass
- 0 = At Risk

The final grade G3 was converted into a binary target variable:

- G3 >= 10: Pass
- G3 < 10: At Risk

## Models Used

The following models were trained and compared:

- Dummy Classifier
- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

## Final Model

The final selected model is:

Gradient Boosting Classifier using the Full Academic Prediction feature set.

This model was selected because it achieved the strongest balance of overall accuracy, balanced accuracy, At Risk recall, and At Risk F1-score.

## Project Files

- app.py: Streamlit application
- student_performance_prediction.ipynb: Jupyter Notebook containing data analysis, preprocessing, model training, and evaluation
- models/student_model.pkl: Saved final machine learning model
- data/student-mat.csv: Student performance dataset
- requirements.txt: Required Python libraries
- images/: Saved charts and evaluation visuals

## How to Run the App Locally

Install dependencies:

```bash
pip install -r requirements.txt