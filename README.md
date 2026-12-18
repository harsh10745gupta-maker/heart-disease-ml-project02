# Heart Disease Prediction — Classification (Project 02)

Machine Learning classification project completed for the **PlutoAcademy AI & ML Internship Program**, comparing three ML algorithms to predict the presence of heart disease.

## Dataset
- **Source:** [Kaggle — Heart Disease Dataset (johnsmith88)](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
- **File Used:** `heart.csv` (1,025 raw rows → 302 unique patient records after duplicate removal; 14 features)

## Project Workflow
1. **Preprocessing:** Audited missing values (0 nulls), removed 723 duplicate rows to prevent data leakage, One-Hot Encoded categorical features (`cp`, `restecg`, `slope`, `thal`), and scaled numerical features with `StandardScaler`.
2. **Feature Selection:** Ran correlation analysis with `target` and dropped weak predictors (`fbs`, `chol`) with `|corr| < 0.10`.
3. **Model Training:** Trained **Logistic Regression**, **Random Forest Classifier**, and **K-Nearest Neighbors (KNN)** on an 80/20 stratified train/test split.
4. **Evaluation:** Compared all three models using **Accuracy**, **Precision**, **Recall**, and **F1 Score**.
5. **Best Model Analysis:** Selected the top-performing model and evaluated its errors using a **Confusion Matrix**.

## Tools Used
Python | Pandas | NumPy | Scikit-Learn | Matplotlib | Seaborn | Google Colab

## Links
- **Google Colab Notebook:** https://colab.research.google.com/drive/1FVV7MoHkjqmaP-JOZr9ZHdVfwFowUECa?authuser=1#scrollTo=BFlt_XgQ5I5P
