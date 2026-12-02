# Heart Attack Prediction from Lifestyle Habits

## Overview
This project predicts whether a person has had a heart attack (`HadHeartAttack`) based on 11 self-reported lifestyle and general health habits from the 2022 CDC Heart Disease dataset:
- `GeneralHealth`, `PhysicalHealthDays`, `MentalHealthDays`, `LastCheckupTime`
- `PhysicalActivities`, `SleepHours`, `BMI`
- `SmokerStatus`, `ECigaretteUsage`, `AlcoholDrinkers`, `AgeCategory`

We compare two machine learning classification models:
1. **Logistic Regression**
2. **Linear SVM**

## Requirements
Make sure you have Python 3 installed along with the required libraries:

```bash
pip install pandas scikit-learn matplotlib seaborn
```

## Project Files
- `heart_2022_with_nans.csv` — Raw dataset used by the models.
- OR `heart_2022_no_nans.csv` — Cleaned dataset used by the models.
- `heart_attack_lifestyle_ml.ipynb` — Preprocesses the 11 features, trains Logistic Regression and Linear SVM, prints evaluations and confusion matrices, and makes comparison plots.

## How to Run
- Download the dataset and make sure it is in the same directory as the .ipynb file. Then, run the .ipynb file.
