import mlflow
import pandas as pd
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

# load the iris dataset
iris = pd.read_csv("https://gist.githubusercontent.com/netj/8836201/raw/6f9306ad21398ea43cba4f7d537619d0e07d5ae3/iris.csv")
X = iris.drop("variety", axis=1)
y = iris["variety"]

# split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# define the parameters for the DecisionTreeClassifier
max_depth = 1
n_estimators = 100

# -----------------------------
# MLflow configuration
# -----------------------------
# 1) set tracking URI first
# mlflow.set_tracking_uri('http://ec2-13-232-161-44.ap-south-1.compute.amazonaws.com:5000')
# print("Tracking URI:", mlflow.get_tracking_uri())

# 2) now set/select experiment
mlflow.set_experiment("iris-rf")

# optional sanity check
from mlflow.tracking import MlflowClient
client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
exp = client.get_experiment_by_name("iris-dt")
print("Experiment found:", exp)

# -----------------------------
# Run training with MLflow
# -----------------------------
# with mlflow.start_run(run_name="himanshu-dt"):
with mlflow.start_run():
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # log parameters, metrics
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("n_estimators", n_estimators)

    mlflow.log_metric("accuracy", accuracy)

    # create and log confusion matrix plot
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png")

    # log confusion matrix plot
    mlflow.log_artifact("confusion_matrix.png")

    # log the current script itself
    mlflow.log_artifact(__file__)

    # log the trained model
    mlflow.sklearn.log_model(rf, artifact_path="random_forest_model")

    # set tags
    mlflow.set_tag("author", "himanshu")
    mlflow.set_tag("model", "RandomForestClassifier")

    # logging dataset   (new addition)
    train_df = X_train
    train_df["variety"] = y_train

    test_df = X_test
    test_df["variety"] = y_test

    train_df = mlflow.data.from_pandas(train_df)
    test_df = mlflow.data.from_pandas(test_df)

    mlflow.log_input(train_df, "train")
    mlflow.log_input(test_df, "test")

    print("accuracy:", accuracy)
    print("confusion matrix:\n", cm)
