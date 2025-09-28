import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from config import CONFIG


def train_model(model_type='random_forest'):
    df = pd.read_csv(CONFIG["processed_path"])


    y = df['target']
    X = df.drop(columns=["species", "target"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if model_type == 'random_forest':
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_type == 'logistic_regression':
        model = LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=200, random_state=42)
    else:
        raise ValueError("model_type randomforest veya logistic regression olmali")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    os.makedirs(CONFIG["models_dir"], exist_ok=True)
    model_path = os.path.join(CONFIG["models_dir"], f"{model_type}_model.pkl")
    joblib.dump(model, model_path)

    metrics = {
        "model_type": model_type,
        "accuracy": float(accuracy),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test))
    }
    with open(os.path.join(CONFIG["models_dir"], f"{model_type}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(CONFIG["models_dir"], "features.json"), "w") as f:
        json.dump(list(X.columns), f, indent=2)

    print(f"Model: {model_type}")
    print(f"Accuracy: {accuracy:.4f}")



    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    return model, metrics

if __name__ == "__main__":
    train_model('random_forest')
    train_model('logistic_regression')
    print("eğitim bitti")
