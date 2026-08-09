# 💰 Salary Prediction

A machine learning project that predicts an individual's salary based on demographic, education, and professional experience features.

The project compares multiple regression algorithms, evaluates their performance using R², MAE, MSE, RMSE, and 5-fold cross-validation, and deploys the selected Linear Regression model using Streamlit.

## 🎥 Demo Video

[▶ Watch the Demo](https://github.com/user-attachments/assets/cd914c23-d449-4162-ab41-e5be83e2ad93)

## 🌐 Live Demo

🔗 **Try the Application Here:**

https://syntecxapp-salary-prediction.streamlit.app/

## 🚀 Project Overview

Salary prediction is a regression problem where the goal is to estimate an individual's salary based on available personal and professional information.

In this project, several machine learning models were trained and compared. After evaluation, **Linear Regression** was selected as the final model because it achieved the best overall test performance while maintaining a very small gap between training and testing performance.

### Final Model

* **Algorithm:** Linear Regression
* **Target:** Original Salary
* **Job Title:** Removed
* **Age:** StandardScaler
* **Years of Experience:** StandardScaler
* **Gender:** One-Hot Encoding
* **Education Level:** One-Hot Encoding
* **Target Transformation:** None

---

## 📊 Dataset Features

The model uses the following features:

| Feature               | Description                      |
| --------------------- | -------------------------------- |
| `Age`                 | Age of the individual            |
| `Gender`              | Gender of the individual         |
| `Education Level`     | Highest education level          |
| `Years of Experience` | Professional experience in years |
| `Salary`              | Target variable                  |

### Removed Feature

`Job Title` was excluded from the final model.

The initial experiment used target encoding for `Job Title`. However, the resulting models showed substantially worse generalization and higher overfitting. Therefore, the feature was removed from the final pipeline.

---

## 🔬 Data Preprocessing

### Numerical Features

The following numerical features were standardized using `StandardScaler`:

* Age
* Years of Experience

Standardization helps put numerical features on a comparable scale.

### Categorical Features

The following categorical features were converted using One-Hot Encoding:

* Gender
* Education Level

`handle_unknown="ignore"` is used so that the application can handle categories that were not present during model training.

### Target Variable

The target salary was kept on its **original scale**.

A log transformation was also tested using:

```python
np.log1p()
```

with predictions converted back using:

```python
np.expm1()
```

However, the log-transformed target produced lower performance on this dataset, so the final model uses the original salary values.

---

## 🤖 Models Compared

The following regression algorithms were evaluated:

* Linear Regression
* Decision Tree Regressor
* Random Forest Regressor
* Gradient Boosting Regressor
* XGBoost Regressor
* CatBoost Regressor
* LightGBM Regressor

Each model was evaluated using:

* R² Score
* Mean Squared Error (MSE)
* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* Training R²
* 5-Fold Cross-Validation R²

---

## 📈 Model Performance

The final comparison without `Job Title` and using the original salary target produced the following results:

| Model                 |    Test R² |           MAE |          RMSE |   Train R² |      CV R² |
| --------------------- | ---------: | ------------: | ------------: | ---------: | ---------: |
| **Linear Regression** | **0.9000** | **10,708.84** | **15,566.66** | **0.9013** | **0.8926** |
| Random Forest         |     0.8963 |     10,837.57 |     15,846.22 |     0.9192 |     0.8794 |
| LightGBM              |     0.8909 |     10,430.59 |     16,258.94 |     0.9160 |     0.8865 |
| CatBoost              |     0.8842 |     10,989.46 |     16,749.82 |     0.9025 |     0.8810 |
| XGBoost               |     0.8746 |     10,722.92 |     17,428.30 |     0.9365 |     0.8958 |
| Gradient Boosting     |     0.8723 |     10,744.80 |     17,591.72 |     0.9415 |     0.8924 |
| Decision Tree         |     0.8712 |     10,869.05 |     17,666.93 |     0.9331 |     0.8829 |

### Why Linear Regression?

Linear Regression achieved the highest test R²:

**R² = 0.9000**

It also had an extremely small training/testing gap:

```text
Train R² = 0.9013
Test R²  = 0.9000
Gap      = 0.0013
```

This indicates that the model generalizes well to unseen data rather than simply memorizing the training set.

---

## 🔍 Target Encoding Experiment

`Job Title` was initially considered because it can contain many unique categories.

Target encoding was tested:

```python
TargetEncoder(
    cols=["Job Title"],
    smoothing=10.0
)
```

However, models using the target-encoded `Job Title` performed significantly worse.

For example, CatBoost achieved approximately:

```text
Test R² = 0.7515
Train R² = 0.9762
```

This indicated substantial overfitting compared with the final model.

After removing `Job Title`, Linear Regression achieved:

```text
Test R² = 0.9000
Train R² = 0.9013
```

Therefore, `Job Title` was removed from the final feature set.

---

## 🔄 Cross-Validation

5-fold cross-validation was used to estimate how well the models generalize to unseen data.

```python
cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
).mean()
```

Cross-validation was performed only on the training set.

The test set was kept separate and used for the final evaluation.

---

## 🧩 Machine Learning Pipeline

The final preprocessing and modeling pipeline follows this structure:

```text
                    Dataset
                       │
                       ▼
                Remove Job Title
                       │
                       ▼
                 Train/Test Split
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
       Numerical Features    Categorical Features
             │                   │
             ▼                   ▼
       StandardScaler       OneHotEncoder
       Age                   Gender
       Experience            Education Level
             │                   │
             └─────────┬─────────┘
                       ▼
               Linear Regression
                       │
                       ▼
                Salary Prediction
```

Using a single `Pipeline` ensures that the exact same preprocessing is applied during both training and prediction.

---

## 🌐 Streamlit Application

The trained model is deployed using Streamlit.

The application allows users to enter:

* Age
* Gender
* Education Level
* Years of Experience

and receive an estimated salary.

### Application Workflow

```text
User Input
    ↓
Streamlit
    ↓
Saved ML Pipeline
    ↓
Preprocessing
    ↓
Linear Regression
    ↓
Predicted Salary
```

---

## 📁 Project Structure

```text
salary-prediction/
│
├── app.py
├── salary_model.pkl
├── requirements.txt
├── README.md
│
└── notebooks/
    └── salary_prediction.ipynb
```

### File Description

| File               | Purpose                                          |
| ------------------ | ------------------------------------------------ |
| `app.py`           | Streamlit web application                        |
| `salary_model.pkl` | Saved preprocessing + Linear Regression pipeline |
| `requirements.txt` | Python dependencies                              |
| `README.md`        | Project documentation                            |
| `notebooks/`       | Model development and experimentation            |

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/abdul-ITexpert/Syntecxhub-Salary-Prediction.git
cd salary-prediction
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

Run:

```bash
streamlit run app.py
```

The Streamlit application will open in your browser.

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* CatBoost
* LightGBM
* Streamlit
* Joblib

---

## 📌 Key Learnings

This project provided practical experience with:

* Regression problems
* Data preprocessing
* Handling categorical variables
* High-cardinality categorical features
* Target encoding
* Feature scaling
* One-hot encoding
* Log transformation
* Model comparison
* Cross-validation
* Overfitting detection
* Model evaluation
* Scikit-learn pipelines
* Model serialization
* Streamlit deployment

One of the main findings was that **a more complex model does not always produce better results**. In this dataset, Linear Regression achieved the strongest combination of performance and generalization.

---

## 🔮 Future Improvements

Possible improvements include:

* Hyperparameter tuning
* Feature engineering
* Better handling of `Job Title`
* Testing additional categorical encoding techniques
* Residual analysis
* Prediction confidence intervals
* Adding model explainability
* Deploying the Streamlit application online

---

## 👨‍💻 Author

**Abdul Hanan**

Machine Learning / AI Enthusiast

This project was developed as part of my practical machine learning learning journey.
