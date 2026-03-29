
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

import joblib
import os

from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError
import mlflow

# Use MLFLOW_TRACKING_URI from environment, fallback to localhost if not set
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("mlops-training-experiment")

api = HfApi()

# -----------------------------
# LOAD TOURISM DATA (MIN CHANGE)
# -----------------------------
from datasets import load_dataset

dataset = load_dataset("Kaddy4613/visit-tourism-dataset")

train_df = dataset['train'].to_pandas()
test_df = dataset['test'].to_pandas() # Corrected to load test split

target = "ProdTaken"

Xtrain = train_df.drop(target, axis=1)
ytrain = train_df[target].values.ravel()

Xtest = test_df.drop(target, axis=1)
ytest = test_df[target].values.ravel()

# -----------------------------
# FEATURES (UPDATED ONLY)
# -----------------------------
numeric_features = [
    'Age', 'CityTier', 'NumberOfPersonVisiting', 'PreferredPropertyStar',
    'NumberOfTrips', 'Passport', 'OwnCar', 'NumberOfChildrenVisiting',
    'MonthlyIncome', 'PitchSatisfactionScore', 'NumberOfFollowups', 'DurationOfPitch'
]

categorical_features = [
    'TypeofContact', 'Occupation', 'Gender', 'MaritalStatus',
    'Designation', 'ProductPitched'
]

# -----------------------------
# CLASS WEIGHT (UNCHANGED)
# -----------------------------
class_weight = ytrain.tolist().count(0) / ytrain.tolist().count(1)

# -----------------------------
# PREPROCESSING (UNCHANGED)
# -----------------------------
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown='ignore'), categorical_features)
)

# -----------------------------
# MODEL (UNCHANGED)
# -----------------------------
xgb_model = xgb.XGBClassifier(scale_pos_weight=class_weight, random_state=42)

# -----------------------------
# PARAM GRID (UNCHANGED)
# -----------------------------
param_grid = {
    'xgbclassifier__n_estimators': [50, 75, 100, 125, 150],
    'xgbclassifier__max_depth': [2, 3, 4],
    'xgbclassifier__colsample_bytree': [0.4, 0.5, 0.6],
    'xgbclassifier__colsample_bylevel': [0.4, 0.5, 0.6],
    'xgbclassifier__learning_rate': [0.01, 0.05, 0.1],
    'xgbclassifier__reg_lambda': [0.4, 0.5, 0.6],
}

model_pipeline = make_pipeline(preprocessor, xgb_model)

# -----------------------------
# TRAINING
# -----------------------------
with mlflow.start_run():

    grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, n_jobs=-1)
    grid_search.fit(Xtrain, ytrain)

    results = grid_search.cv_results_

    for i in range(len(results['params'])):
        with mlflow.start_run(nested=True):
            mlflow.log_params(results['params'][i])
            mlflow.log_metric("mean_test_score", results['mean_test_score'][i])
            mlflow.log_metric("std_test_score", results['std_test_score'][i])

    mlflow.log_params(grid_search.best_params_)

    best_model = grid_search.best_estimator_

    classification_threshold = 0.45

    y_pred_train = (best_model.predict_proba(Xtrain)[:, 1] >= classification_threshold).astype(int)
    y_pred_test = (best_model.predict_proba(Xtest)[:, 1] >= classification_threshold).astype(int)

    train_report = classification_report(ytrain, y_pred_train, output_dict=True)
    test_report = classification_report(ytest, y_pred_test, output_dict=True)

    mlflow.log_metrics({
        "train_accuracy": train_report['accuracy'],
        "train_precision": train_report['1']['precision'],
        "train_recall": train_report['1']['recall'],
        "train_f1-score": train_report['1']['f1-score'],
        "test_accuracy": test_report['accuracy'],
        "test_precision": test_report['1']['precision'],
        "test_recall": test_report['1']['recall'],
        "test_f1-score": test_report['1']['f1-score']
    })

    # Save model
    model_path = "best_tourism_model.joblib"
    joblib.dump(best_model, model_path)

    mlflow.log_artifact(model_path, artifact_path="model")

    print(f"Model saved: {model_path}")

    # -----------------------------
    # HF UPLOAD (MIN CHANGE)
    # -----------------------------
    repo_id = "Kaddy4613/visit-tourism-model"

    try:
        api.repo_info(repo_id=repo_id, repo_type="model")
    except RepositoryNotFoundError:
        create_repo(repo_id=repo_id, repo_type="model", private=False)

    api.upload_file(
        path_or_fileobj=model_path,
        path_in_repo=model_path,
        repo_id=repo_id,
        repo_type="model",
    )

print("Training complete.")
