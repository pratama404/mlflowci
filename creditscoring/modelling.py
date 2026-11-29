import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import random
import numpy as np

mlflow.set_tracking_uri("http://127.0.0.1:5000/")
mlflow.set_experiment("Latihan Credit Scoring")

data = pd.read_csv("train_pca.csv")

X_train, X_Test, y_train, y_test = train_test_split(
    data.drop("Credit_Score", axis=1),
    data["Credit_Score"],
    random_state=42,
    test_size=0.2,
)

input_example = X_train[0:5]

with mlflow.start_run():
    #log parameter
    n_estimators = 505
    max_depth = 37
    mlflow.autolog()
    #training model
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        input_example=input_example
    )

    model.fit(X_train, y_train)
    #log metrics
    acuracy = model.score(X_Test, y_test)
    mlflow.log_metric("acuracy", acuracy)
                                   