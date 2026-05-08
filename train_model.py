import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from xgboost import XGBClassifier

# Define models
models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "NeuralNetwork": MLPClassifier(max_iter=1000, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
    "PCA_LogisticRegression": Pipeline([
        ("pca", PCA(n_components=10)),
        ("logreg", LogisticRegression(max_iter=1000, random_state=42))
    ])
}

results = {}

# Load dataset
data = pd.read_csv("disease_dataset.csv")
X = data.drop("disease", axis=1)

label_encoder = LabelEncoder()
y = pd.Series(label_encoder.fit_transform(data["disease"]))
print(X.head())
print(y.head())

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train and evaluate each model
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_scaled)
    else:
        y_prob = model.decision_function(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob, multi_class='ovr')
    results[name] = {"accuracy": acc, "auc": auc}

    # Save each model
    joblib.dump(model, f"{name.replace(' ', '_')}_model.pkl")

# Find best model
best_model_name = max(results, key=lambda x: results[x]["accuracy"])
best_model = models[best_model_name]

# Save best model, scaler, and label encoder
joblib.dump(best_model, "best_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
joblib.dump(X.columns.tolist(), "feature_names.pkl")

# Print results
for name, metrics in results.items():
    print(f"{name}: Accuracy = {metrics['accuracy']}, AUC = {metrics['auc']}")
print(f"Saved {best_model_name} as best_model.pkl")
