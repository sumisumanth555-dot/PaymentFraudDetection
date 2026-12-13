
import sys
import joblib
import numpy as np

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "modules"))

from preprocessing import load_and_preprocess

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE


print("=" * 55)
print(" FRAUDSHIELD - OPTIMISED ANN TRAINING")
print("=" * 55)

# 1. Load dataset
X, y = load_and_preprocess()

# 2. Create train, validation and test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# 3. Scale features using training data only
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# 4. Balance training data only
print("\nApplying undersampling...")

under_sampler = RandomUnderSampler(
    sampling_strategy=0.10,
    random_state=42
)

X_under, y_under = under_sampler.fit_resample(
    X_train_scaled, y_train
)

print("After undersampling:")
print(y_under.value_counts())

print("\nApplying SMOTE...")

smote = SMOTE(
    sampling_strategy=0.50,
    random_state=42,
    k_neighbors=3
)

X_resampled, y_resampled = smote.fit_resample(
    X_under, y_under
)

print("After SMOTE:")
print(y_resampled.value_counts())

# 5. Build ANN
ann_model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    max_iter=50,
    early_stopping=True,
    validation_fraction=0.10,
    n_iter_no_change=8,
    random_state=42,
    verbose=True
)

# 6. Train ANN
print("\nTraining ANN...")
ann_model.fit(X_resampled, y_resampled)

# 7. Select threshold using validation data
print("\nOptimising fraud detection threshold...")

val_probabilities = ann_model.predict_proba(
    X_val_scaled
)[:, 1]

precisions, recalls, thresholds = precision_recall_curve(
    y_val, val_probabilities
)

# Prefer a threshold achieving at least 20% precision
minimum_precision = 0.20

valid_indices = np.where(
    precisions[:-1] >= minimum_precision
)[0]

if len(valid_indices) > 0:
    f1_values = (
        2 * precisions[valid_indices] * recalls[valid_indices]
        / (
            precisions[valid_indices]
            + recalls[valid_indices]
            + 1e-10
        )
    )

    best_index = valid_indices[np.argmax(f1_values)]

else:
    # Fallback: choose the threshold with the best F1
    f1_values = (
        2 * precisions[:-1] * recalls[:-1]
        / (
            precisions[:-1]
            + recalls[:-1]
            + 1e-10
        )
    )

    best_index = np.argmax(f1_values)

best_threshold = float(thresholds[best_index])

print("\nSelected threshold:", round(best_threshold, 4))
print("Validation precision:", round(precisions[best_index], 4))
print("Validation recall:", round(recalls[best_index], 4))
print("Validation F1:", round(
    2 * precisions[best_index] * recalls[best_index]
    / (precisions[best_index] + recalls[best_index] + 1e-10),
    4
))

# 8. Final evaluation on untouched test data
print("\nEvaluating on test data...")

test_probabilities = ann_model.predict_proba(
    X_test_scaled
)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\n" + "=" * 55)
print(" FINAL ANN EVALUATION")
print("=" * 55)

print("Threshold:", round(best_threshold, 4))

print("Accuracy:",
      round(accuracy_score(y_test, test_predictions), 4))

print("Precision:",
      round(precision_score(y_test, test_predictions, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_test, test_predictions, zero_division=0), 4))

print("F1 Score:",
      round(f1_score(y_test, test_predictions, zero_division=0), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, test_probabilities), 4))

print("PR-AUC:",
      round(average_precision_score(y_test, test_probabilities), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["Legitimate", "Fraud"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

# 9. Save model files
save_directory = PROJECT_ROOT / "saved_models"
save_directory.mkdir(exist_ok=True)

joblib.dump(ann_model, save_directory / "ann_model.pkl")
joblib.dump(scaler, save_directory / "scaler.pkl")
joblib.dump(list(X.columns), save_directory / "feature_names.pkl")
joblib.dump(best_threshold, save_directory / "threshold.pkl")

print("\nAll model files saved successfully!")
print("ANN TRAINING AND OPTIMISATION COMPLETED!")
