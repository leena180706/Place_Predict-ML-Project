
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from src.features import add_engineered_features

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

os.makedirs("models", exist_ok=True)

# STEP 1: LOAD CLEANED DATASET

print("\nSTEP 1: LOADING CLEANED DATASET")

CLEAN_PATH = "data/cleaned_student_career_success_dataset.csv"

if not os.path.exists(CLEAN_PATH):
    raise FileNotFoundError(
        "Cleaned dataset not found! Run python cleaning.py first."
    )

df = pd.read_csv(CLEAN_PATH)

print("Dataset Shape:", df.shape)
print("Dataset Loaded Successfully!")


# STEP 2: REMOVE UNNECESSARY AND LEAKAGE COLUMNS

print("\nSTEP 2: REMOVING UNNECESSARY COLUMNS")

TARGET = "Placement_Status"

if TARGET not in df.columns:
    raise ValueError("Placement_Status column not found!")

drop_columns = [
    "Student_ID",
    "Age",
    "Gender",
    "Employability_Score",
    "Company_Tier",
    "Career_Field",
    "Placement_Mode",
    "Starting_Salary_USD"
]

df = df.drop(
    columns=[col for col in drop_columns if col in df.columns]
)

print("Unnecessary columns removed.")


# STEP 3: SEPARATE INPUT AND OUTPUT

print("\nSTEP 3: SEPARATING INPUT AND OUTPUT")

y = df[TARGET].map({
    "Not Placed": 0,
    "Placed": 1
})

if y.isna().any():
    raise ValueError("Unexpected values in Placement_Status.")

X_raw = df.drop(columns=[TARGET])

print("Input Features:", X_raw.shape[1])
print("Target Column:", TARGET)


# STEP 4: FEATURE ENGINEERING

print("\nSTEP 4: FEATURE ENGINEERING")

X = add_engineered_features(X_raw)

engineered_features = [
    "Technical_Strength_Score",
    "Practical_Experience_Score",
    "Communication_Score",
    "Interview_Readiness_Score",
    "Professional_Profile_Score"
]

print("\nNew Features Created:")

for feature in engineered_features:
    print("-", feature)

print("Total Features:", X.shape[1])


# STEP 5: DATA PREPROCESSING

print("\nSTEP 5: DATA PREPROCESSING")

numeric_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()


def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])


# STEP 6: TRAIN-TEST SPLIT

print("\nSTEP 6: TRAIN TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# STEP 7: DEFINE ML MODELS

print("\nSTEP 7: DEFINING ML MODELS")

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=250,
        max_depth=14,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}


# STEP 8: MODEL TRAINING AND EVALUATION

print("\nSTEP 8: MODEL TRAINING AND EVALUATION")

results = []

best_model = None
best_model_name = ""
best_f1 = -1

logistic_regression_pipeline = None
decision_tree_pipeline = None
random_forest_pipeline = None

for name, algorithm in models.items():

    print("\n================================")
    print("MODEL:", name)
    print("================================")

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    auc = roc_auc_score(y_test, probabilities)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Not Placed", "Placed"]
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    if name == "Logistic Regression":
        logistic_regression_pipeline = pipeline

    if name == "Decision Tree":
        decision_tree_pipeline = pipeline

    if name == "Random Forest":
        random_forest_pipeline = pipeline

    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline
        best_model_name = name


# STEP 9: LOGISTIC REGRESSION FEATURE IMPORTANCE

print("\n================================")
print("LOGISTIC REGRESSION FEATURE IMPORTANCE")
print("================================")

lr = logistic_regression_pipeline.named_steps["model"]

lr_feature_names = (
    logistic_regression_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

lr_coefficients = lr.coef_[0]

lr_importance_df = pd.DataFrame({
    "Feature": lr_feature_names,
    "Coefficient": lr_coefficients,
    "Importance": abs(lr_coefficients)
})

lr_importance_df = lr_importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Logistic Regression Features:")
print(lr_importance_df.head(15).to_string(index=False))

lr_importance_df.to_csv(
    "logistic_regression_feature_importance.csv",
    index=False
)


# STEP 10: DECISION TREE FEATURE IMPORTANCE

print("\n================================")
print("DECISION TREE FEATURE IMPORTANCE")
print("================================")

tree = decision_tree_pipeline.named_steps["model"]

tree_feature_names = (
    decision_tree_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

tree_importances = tree.feature_importances_

tree_importance_df = pd.DataFrame({
    "Feature": tree_feature_names,
    "Importance": tree_importances
})

tree_importance_df = tree_importance_df.sort_values(
    by="Importance",
    ascending=False
)

selected_features = tree_importance_df[
    tree_importance_df["Importance"] > 0
]

print("\nFeatures Actually Used by Decision Tree:")
print(selected_features.to_string(index=False))

print("\nTop 10 Decision Tree Features:")
print(tree_importance_df.head(10).to_string(index=False))

tree_importance_df.to_csv(
    "decision_tree_feature_importance.csv",
    index=False
)


# STEP 11: PRINT DECISION TREE RULES

print("\n================================")
print("DECISION TREE RULES")
print("================================")

tree_rules = export_text(
    tree,
    feature_names=list(tree_feature_names),
    max_depth=3
)

print(tree_rules)


# STEP 12: SAVE DECISION TREE DIAGRAM

print("\n================================")
print("SAVING DECISION TREE DIAGRAM")
print("================================")

plt.figure(figsize=(25, 12))

plot_tree(
    tree,
    feature_names=tree_feature_names,
    class_names=["Not Placed", "Placed"],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=7
)

plt.title("Student Placement Prediction - Decision Tree")

plt.savefig(
    "decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Decision Tree diagram saved successfully.")


# STEP 13: RANDOM FOREST FEATURE IMPORTANCE

print("\n================================")
print("RANDOM FOREST FEATURE IMPORTANCE")
print("================================")

rf = random_forest_pipeline.named_steps["model"]

rf_feature_names = (
    random_forest_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

rf_importances = rf.feature_importances_

rf_importance_df = pd.DataFrame({
    "Feature": rf_feature_names,
    "Importance": rf_importances
})

rf_importance_df = rf_importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Random Forest Features:")
print(rf_importance_df.head(15).to_string(index=False))

rf_importance_df.to_csv(
    "random_forest_feature_importance.csv",
    index=False
)


# STEP 14: PRINT FIRST RANDOM FOREST TREE

print("\n================================")
print("RANDOM FOREST - FIRST TREE RULES")
print("================================")

first_tree = rf.estimators_[0]

rf_tree_rules = export_text(
    first_tree,
    feature_names=list(rf_feature_names),
    max_depth=3
)

print(rf_tree_rules)


# STEP 15: SAVE RANDOM FOREST TREE DIAGRAM

print("\n================================")
print("SAVING RANDOM FOREST TREE DIAGRAM")
print("================================")

plt.figure(figsize=(25, 12))

plot_tree(
    first_tree,
    feature_names=rf_feature_names,
    class_names=["Not Placed", "Placed"],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=7
)

plt.title("Random Forest - First Decision Tree")

plt.savefig(
    "random_forest_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Random Forest Tree diagram saved successfully.")


# STEP 16: MODEL COMPARISON

print("\n================================")
print("FINAL MODEL COMPARISON")
print("================================")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print(results_df.to_string(index=False))

results_df.to_csv(
    "model_comparison.csv",
    index=False
)


# STEP 17: SAVE BEST MODEL

print("\n================================")
print("SAVING BEST MODEL")
print("================================")

joblib.dump(
    best_model,
    "models/placement_model.pkl"
)

joblib.dump(
    X_raw.columns.tolist(),
    "models/input_columns.pkl"
)


# STEP 18: FINAL RESULT

print("\n================================")
print("FINAL RESULT")
print("================================")

print("Best Model:", best_model_name)
print("Best F1 Score:", round(best_f1, 4))

print("\nFiles Saved Successfully:")
print("1. models/placement_model.pkl")
print("2. models/input_columns.pkl")
print("3. model_comparison.csv")
print("4. logistic_regression_feature_importance.csv")
print("5. decision_tree_feature_importance.csv")
print("6. random_forest_feature_importance.csv")
print("7. decision_tree.png")
print("8. random_forest_tree.png")

print("\nTraining Completed Successfully!")
