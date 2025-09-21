from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pandas as pd
import mlflow

df = pd.read_csv("https://raw.githubusercontent.com/npradaschnor/Pima-Indians-Diabetes-Dataset/refs/heads/master/diabetes.csv")

# split the dataset into features and target variable
X = df.drop("Outcome", axis = 1)
y = df["Outcome"]

# split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# define the model
rf = RandomForestClassifier(random_state=42)

# defining parameter grid for GrisdSearchCV
param_grid = {
    'n_estimators': [10, 50, 100],
    'max_depth': [None, 10, 20, 30],
    # 'min_samples_split': [2, 5, 10]
}

# applying GridSearchCV
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)

mlflow.set_experiment("diabetes-rf-hp")

with mlflow.start_run(run_name = "grid-search") as parent:
    grid_search.fit(X_train, y_train)

    # log all the children
    for i in range(len(grid_search.cv_results_['params'])):
        print(i)
        with mlflow.start_run(nested=True) as child:
            mlflow.log_params(grid_search.cv_results_['params'][i])
            mlflow.log_metric("accuracy", grid_search.cv_results_['mean_test_score'][i])



    # displaying best parameters and the best score
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    # log params (here we are logging only the best params from grid search)
    mlflow.log_params(best_params)

    # log metrics
    mlflow.log_metric("accuracy", best_score)

    # log data
    train_df = X_train
    train_df["Outcome"] = y_train

    train_df = mlflow.data.from_pandas(train_df)
    mlflow.log_input(train_df, "training")

    test_df = X_test
    test_df["Outcome"] = y_test

    test_df = mlflow.data.from_pandas(test_df)
    mlflow.log_input(test_df, "validation")

    # source code
    mlflow.log_artifact(__file__)

    # model
    mlflow.sklearn.log_model(grid_search.best_estimator_, "random-forest")

    # tags
    mlflow.set_tag("author", "himanshu")

    print("Best Parameters:", best_params)
    print("Best Score:", best_score)