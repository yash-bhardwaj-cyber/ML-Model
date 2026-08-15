import os
import numpy as np
import pandas as pd
import joblib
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


MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def buildPipeline(num_attribute,cat_attribute):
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
    return full_piplines

if not os.path.exists(MODEL_FILE):
    # Lets train the model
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
        strat_test_set.to_csv("input.csv",index = False)
    for sets in (strat_train_set,strat_test_set):
        sets.drop('income_cat', axis =1 , inplace =True)
    housing = strat_train_set
    housing_label = housing['median_house_value'].copy()
    housing_feature = housing.drop('median_house_value',axis=1)
    num_attribute = housing_feature.drop('ocean_proximity',axis=1).columns.tolist()
    cat_attribute = ['ocean_proximity']
    pipeline = buildPipeline(num_attribute,cat_attribute)
    housing_prepared = pipeline.fit_transform(housing_feature)
    # print(housing_prepared)
    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared,housing_label)
    joblib.dump(model,MODEL_FILE)
    joblib.dump(pipeline,PIPELINE_FILE)
    print("Model is Trained congrats!")

else:
    # Lets do inFerence
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    
    input_data = pd.read_csv("input.csv")
    transform_data = pipeline.transform(input_data)
    predictions = model.predict(transform_data)
    input_data['median_house_value'] = predictions
    input_data.to_csv("output.csv",index=False)
    print("Thaku For Prediction, Result saved to Output.csv Enjoy!")

