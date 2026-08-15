# 🏠 California House Price Prediction

A Machine Learning project that predicts **California house prices** using the California Housing dataset. The project uses **Scikit-learn** and a **Random Forest Regressor**, along with data preprocessing pipelines for numerical and categorical features.

The dataset used in this project was obtained from **Kaggle**.

---

## 📌 Project Overview

The objective of this project is to build a machine learning model that can predict the **median house value** of properties in California based on features such as:

* Longitude
* Latitude
* Housing Median Age
* Total Rooms
* Total Bedrooms
* Population
* Households
* Median Income
* Ocean Proximity

The project performs:

1. Loading the California housing dataset
2. Creating income categories for stratified sampling
3. Splitting the dataset into training and testing sets
4. Handling missing numerical values
5. Scaling numerical features
6. Encoding categorical features
7. Training a Random Forest Regression model
8. Saving the trained model and preprocessing pipeline
9. Loading the saved model for prediction
10. Saving prediction results to a CSV file

---

## 📂 Project Structure

```text
Project-California/
│
├── housing.csv          # California housing dataset
├── main_new.py          # Main ML training and prediction script
├── main_old.py          # Previous version of the script
├── input.csv            # Input/test data used for prediction
├── output.csv           # Generated predictions
├── .gitignore           # Files excluded from Git
└── README.md            # Project documentation
```

> `model.pkl` and `pipeline.pkl` are generated locally after training and are excluded from GitHub because of their large file size.

---

## 📊 Dataset

The project uses the **California Housing dataset**, obtained from Kaggle.

The dataset contains information about different housing districts in California.

### Important Features

| Feature              | Description                                     |
| -------------------- | ----------------------------------------------- |
| `longitude`          | Longitude coordinate of the district            |
| `latitude`           | Latitude coordinate of the district             |
| `housing_median_age` | Median age of houses in the district            |
| `total_rooms`        | Total number of rooms                           |
| `total_bedrooms`     | Total number of bedrooms                        |
| `population`         | Population of the district                      |
| `households`         | Number of households                            |
| `median_income`      | Median income of households                     |
| `ocean_proximity`    | Location relative to the ocean                  |
| `median_house_value` | Target variable representing median house value |

---

## 🛠️ Technologies Used

* **Python**
* **NumPy**
* **Pandas**
* **Scikit-learn**
* **Joblib**

### Machine Learning Techniques

* Stratified Sampling
* Missing Value Imputation
* Feature Scaling
* One-Hot Encoding
* Column Transformer
* Pipeline
* Random Forest Regression

---

## 🔄 Machine Learning Workflow

```text
California Housing Dataset
          ↓
    Load Dataset
          ↓
Create Income Categories
          ↓
 Stratified Train/Test Split
          ↓
Separate Features & Target
          ↓
       Preprocessing
      ↙            ↘
 Numerical       Categorical
 Features         Features
      ↓               ↓
Median Imputation  One-Hot Encoding
      ↓
Standard Scaling
      ↓
ColumnTransformer
          ↓
Random Forest Regressor
          ↓
      Train Model
          ↓
Save Model + Pipeline
          ↓
      Prediction
          ↓
     output.csv
```

---

## 🧹 Data Preprocessing

### 1. Stratified Sampling

An `income_cat` feature is created from `median_income`:

```python
housing["income_cat"] = pd.cut(
    housing["median_income"],
    bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf],
    labels=[1, 2, 3, 4, 5]
)
```

`StratifiedShuffleSplit` is then used to create a representative training and testing dataset.

---

### 2. Numerical Features

The numerical preprocessing pipeline performs:

```text
Missing Values
     ↓
Median Imputation
     ↓
Standard Scaling
```

This is implemented using:

* `SimpleImputer(strategy="median")`
* `StandardScaler()`

---

### 3. Categorical Features

The `ocean_proximity` column is categorical.

It is converted into numerical features using:

```python
OneHotEncoder(handle_unknown='ignore')
```

Using `handle_unknown='ignore'` allows the model to handle previously unseen categories during prediction.

---

## 🤖 Machine Learning Model

The project uses:

```python
RandomForestRegressor(random_state=42)
```

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a stronger prediction.

The model is trained using the preprocessed housing features and:

```text
Target = median_house_value
```

---

## 💾 Model Saving

After training, the model and preprocessing pipeline are saved using Joblib:

```python
joblib.dump(model, "model.pkl")
joblib.dump(pipeline, "pipeline.pkl")
```

This allows the trained model to be reused without training it again every time.

These files are intentionally excluded from the Git repository because `model.pkl` is larger than GitHub's standard 100 MB file limit.

---

## 🔮 Prediction Process

When `model.pkl` already exists, the program enters inference mode.

It:

1. Loads the trained model
2. Loads the preprocessing pipeline
3. Reads `input.csv`
4. Transforms the input data
5. Generates house price predictions
6. Adds predictions to the input data
7. Saves the result as `output.csv`

The prediction process is:

```text
input.csv
   ↓
Preprocessing Pipeline
   ↓
Trained Random Forest Model
   ↓
House Price Prediction
   ↓
output.csv
```

---

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/yash-bhardwaj-cyber/ML-Model.git
```

### 2. Navigate to the Project

```bash
cd ML-Model
```

### 3. Install Required Libraries

```bash
pip install numpy pandas scikit-learn joblib
```

### 4. Add the Dataset

Make sure `housing.csv` is present in the project directory.

### 5. Run the Python Script

```bash
python main_new.py
```

### First Run

If `model.pkl` does not exist, the program will:

```text
Load Dataset
      ↓
Preprocess Data
      ↓
Train Random Forest
      ↓
Save model.pkl
      ↓
Save pipeline.pkl
```

You should see:

```text
Model is Trained congrats!
```

### Subsequent Runs

If the model already exists, the program will load the saved model and generate predictions.

The result will be saved as:

```text
output.csv
```

---

## 📁 Generated Files

### `model.pkl`

Contains the trained Random Forest regression model.

### `pipeline.pkl`

Contains the preprocessing pipeline used to transform the input features.

### `input.csv`

Contains the test/input data used for prediction.

### `output.csv`

Contains the original input data along with the predicted:

```text
median_house_value
```

---

## 🎯 Objective

The main objective of this project is to understand and implement a complete machine learning workflow, including:

* Data loading
* Data preprocessing
* Stratified sampling
* Feature engineering
* Pipeline creation
* Model training
* Model persistence
* Prediction

---

## 📚 Libraries

```python
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
```

---

## 🔐 Git Configuration

Large trained model files are excluded from the repository using `.gitignore`:

```text
model.pkl
pipeline.pkl
```

The dataset and source code can be included in the repository as long as their file sizes comply with GitHub's file-size limits.

---

## 👨‍💻 Author

**Yash Sharma**

Machine Learning Project — California House Price Prediction

---

## 📌 Future Improvements

Possible improvements to this project include:

* Hyperparameter tuning using `GridSearchCV` or `RandomizedSearchCV`
* Comparing Random Forest with Linear Regression and other regression models
* Adding model evaluation metrics such as RMSE and MAE
* Creating visualizations for exploratory data analysis
* Creating a web interface using Flask or Streamlit
* Deploying the trained model as a prediction API

---

## ⭐ Conclusion

This project demonstrates a complete **end-to-end machine learning pipeline** for California house price prediction, from dataset preprocessing to model training and prediction.

The use of Scikit-learn pipelines makes the preprocessing process reusable and consistent between training and prediction.
