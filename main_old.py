from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score
import pandas as pd
import numpy as np
import matplotlib as plt
# 1.Load the Dataset
housing = pd.read_csv('housing.csv')
# print(housing)

housing["income_cat"] = pd.cut(housing["median_income"],
                             bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf],
                             labels=[1, 2, 3, 4, 5])
# print(housing.head())
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_index, test_index in split.split(housing, housing["income_cat"]):
    strat_train_set = housing.loc[train_index]
    strat_test_set = housing.loc[test_index]

for sets in (strat_train_set,strat_test_set):
    sets.drop('income_cat', axis =1 , inplace =True)
data = strat_train_set.copy()

# 3. Seperate Features and Lables
housing_label = data['median_house_value'].copy()
housing = data.drop('median_house_value',axis=1)
# print(housing,housing_label)

# 4.  Seperate Numerical and cateogrical 
num_attribute = housing.drop('ocean_proximity',axis=1).columns.tolist()
cat_attribute = ['ocean_proximity']
#5. Lets make Numerical and Categorical Pipelines
num_pipelines = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("standardize", StandardScaler())
])
cat_pipelines = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown='ignore'))
])

# construct The Full Pipelines
full_piplines = ColumnTransformer([
    ("num",num_pipelines,num_attribute),
    ("col",cat_pipelines,cat_attribute)
])

# 6. Tranform the data
hosuing_prepared = full_piplines.fit_transform(housing)
# print(hosuing_prepared)

# 7. Train the model
# a). LinearRegression-Mode
# lin_reg = LinearRegression()
# lin_reg.fit(hosuing_prepared,housing_label)
# lin_pred = lin_reg.predict(hosuing_prepared)
# lin_rmse = root_mean_squared_error(housing_label,lin_pred)
# print(f"The Root mean squared Error for Linear Regression is :- {lin_rmse}")

# b). Decision Tree Model
# dec_reg = DecisionTreeRegressior()
# dec_reg.fit(hosuing_prepared,housing_label)
# dec_pred = dec_reg.predict(hosuing_prepared)
# dec_rmse = root_mean_squared_error(housing_label,dec_pred)
# print(f"The Root mean squared Error for Decision Tree classifier is :- {dec_rmse}")

# RandomForest-Regression (it Give error only my laptop because of Ram-allocation less)
# ran_reg = RandomForestRegressor()
# ran_reg.fit(hosuing_prepared,housing_label)
# ran_pred = ran_reg.predict(hosuing_prepared)
# ran_rmse = root_mean_squared_error(housing_label,ran_pred)
# print(f"The Root mean squared Error for Random Forest classifier is :- {ran_rmse}")

# a). 
lin_reg = LinearRegression()
lin_reg.fit(hosuing_prepared,housing_label)
lin_pred = lin_reg.predict(hosuing_prepared)
# lin_rmse = root_mean_squared_error(housing_label,lin_pred)
tree_rmses_LRR = -cross_val_score(
    lin_reg,
    hosuing_prepared,
    housing_label,
    scoring="neg_root_mean_squared_error",
    cv=10
)
# print(f"The Root mean squared Error for Linear Regression is :- {lin_rmse}")

print(pd.Series(tree_rmses_LRR).describe())

# b). Decision Tree Model(if give 0 then we will take cross_val_score)
dec_reg = DecisionTreeRegressor()
dec_reg.fit(hosuing_prepared,housing_label)
dec_pred = dec_reg.predict(hosuing_prepared)
# dec_rmse = root_mean_squared_error(housing_label,dec_pred)
tree_rmses_DTR = -cross_val_score(
    dec_reg,
    hosuing_prepared,
    housing_label,
    scoring="neg_root_mean_squared_error",
    cv=10
)
# print(f"The Root mean squared Error for Decision Tree classifier is :- {tree_rmes}")
print(pd.Series(tree_rmses_DTR).describe())
# c).
ran_reg = RandomForestRegressor()
ran_reg.fit(hosuing_prepared,housing_label)
ran_pred = ran_reg.predict(hosuing_prepared)
# ran_rmse = root_mean_squared_error(housing_label,ran_pred)
tree_rmses_RFR = -cross_val_score(
    ran_reg,
    hosuing_prepared,
    housing_label,
    scoring="neg_root_mean_squared_error",
    cv=10
)
# print(f"The Root mean squared Error for Random Forest classifier is :- {tree_rmses_RFR}")
print(pd.Series(tree_rmses_RFR).describe())