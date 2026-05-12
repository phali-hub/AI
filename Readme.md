MedPredict System
Artificial Intelligence Group Project

Project Overview
MedPredict is an Artificial Intelligence-based system designed to classify patient medical conditions using drug review data. The system focuses on three target conditions: Depression, High Blood Pressure, and Type 2 Diabetes. It analyses patient-written drug reviews together with structured features such as ratings and usefulness scores to predict the most likely medical condition associated with the review.
The primary objective of this project is to demonstrate how machine learning and natural language processing techniques can be applied to real-world healthcare text data in order to support decision-making and improve insight extraction from patient feedback.

Problem Statement
Online drug review platforms generate large volumes of unstructured textual data that are difficult to analyse manually. This makes it challenging to identify patterns related to treatment effectiveness and patient experiences.
This system addresses this challenge by developing a machine learning model that can, automatically classify patient reviews into medical conditions, extract meaningful patterns from unstructured text data, support drug recommendation based on predicted conditions 

System Objectives
To preprocess and clean raw drug review data for analysis 
To convert textual data into numerical representations using TF-IDF 
To build a multi-class classification model for medical condition prediction 
To optimise model performance using hyperparameter tuning 
To develop an interactive prediction dashboard for user interaction 

Methodology
The system follows a structured machine learning pipeline:
Data Collection and Cleaning
The dataset was filtered to include only relevant conditions. Missing values and duplicate records were removed to ensure data quality and reliability.
Text Preprocessing

Natural Language Processing techniques were applied to prepare the text data:
Conversion to lowercase 
Removal of special characters and noise 
Tokenisation and lemmatisation 
Stop-word removal while preserving important negations 
Feature Tuning

Two types of features were used:
Text Features: TF-IDF representation with unigrams and bigrams 
Numerical Features: Review length, rating, and usefulness score 

Model Development
A Multinomial Logistic Regression model was selected due to its efficiency and strong performance on high-dimensional sparse text data. The model also supports multi-class classification and produces well-calibrated probability outputs.

Model Tuning
Hyperparameter tuning was performed using GridSearchCV with 5-fold Stratified Cross-Validation. Parameters tuned included:TF-IDF maximum features, N-gram range, Regularisation strength (C) and Maximum iterations 
Model Evaluation
The model was evaluated using the following metrics ,accuracy, precision, F1-score (Macro and Weighted) and Confusion Matrix. Macro F1-score was used as the primary evaluation metric to ensure equal importance across all classes.

System Features
The MedPredict system includes the following functionalities:
Prediction of medical conditions from user input text 
Probability distribution across all target conditions 
Confidence score for predictions 
Drug recommendation based on predicted condition 
Interactive and responsive dashboard interface 
Technologies Used
Python 
Scikit-learn 
Pandas 
NumPy 
SpaCy (Natural Language Processing) 
TF-IDF Vectorizer 
HTML, CSS, JavaScript (Frontend Dashboard) 

Output Description
The system produces, predicted medical condition, model confidence score, probability distribution across conditions and recommended drugs with ratings and review statistics 

Conclusion
The MedPredict system demonstrates the effectiveness of combining machine learning and natural language processing techniques for healthcare text analysis. The final model is capable of accurately classifying patient reviews and providing meaningful insights that can assist in understanding drug effectiveness and supporting recommendation systems.

