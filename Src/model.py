import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV

data = pd.read_csv("../Data/Loan_Prediction_DataSet.csv")
# print(data.head())
# print(data.info())

data = data.drop("Loan_ID",axis = 1)

X = data.drop("Loan_Status",axis = 1)
y = data["Loan_Status"]
print("Features: ",X.shape)
print("Class: ",y.shape)
print(y.value_counts())

numeric_features = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]
categorical_features = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area"
]

numeric_transformer = Pipeline([
    ("imputer",SimpleImputer(strategy = "mean")),
    ("scaler",StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer",SimpleImputer(strategy = "most_frequent")),
    ("encoder",OneHotEncoder(handle_unknown = "ignore"))
])

preprocessor = ColumnTransformer([
    ("num",numeric_transformer,numeric_features),
    ("cat",categorical_transformer,categorical_features)
])


X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size = 0.2, random_state = 42
)

model_pipeline = Pipeline([
    ("preprocessing",preprocessor),
    ("model",LogisticRegression(max_iter=1000))
])

model_pipeline.fit(X_train,y_train)

y_pred = model_pipeline.predict(X_test)

print("Accuracy: ", accuracy_score(y_test,y_pred))

param_grid = {
    "model__C" : [0.01,0.1,1,10],
    "model__penalty" : ["l1","l2"],
    "model__solver" : ["liblinear"]
}

grid = GridSearchCV(
    model_pipeline,
    param_grid,
    cv = 5,
    scoring = "accuracy"    
)

grid.fit(X_train,y_train)

print("Best Parameters: ",grid.best_params_)
print("Best CV Accuracy: ",grid.best_score_)

best_model = grid.best_estimator_

y_pred_final = best_model.predict(X_test)

print("Final test Accuracy (Optimized) : ", accuracy_score(y_test,y_pred_final))