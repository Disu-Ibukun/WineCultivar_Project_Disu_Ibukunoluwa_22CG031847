# Wine Cultivar Origin Prediction Model Development
# Using Random Forest Classifier

import pandas as pd
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, classification_report, confusion_matrix)
import joblib
import warnings
warnings.filterwarnings('ignore')

# 1. Load the Wine dataset
print("=" * 70)
print("🍷 WINE CULTIVAR ORIGIN PREDICTION - MODEL DEVELOPMENT 🍷")
print("=" * 70)
print("\n📊 Loading Wine dataset from sklearn...")

wine_data = load_wine()
df = pd.DataFrame(wine_data.data, columns=wine_data.feature_names)
df['cultivar'] = wine_data.target

print(f"Dataset shape: {df.shape}")
print(f"Cultivar classes: {wine_data.target_names}")
print(f"Number of samples per class:")
for i, name in enumerate(wine_data.target_names):
    count = (wine_data.target == i).sum()
    print(f"  {name}: {count} samples")

# 2. Feature Selection - Using 6 features from the available list
# Selected features: alcohol, flavanoids, color_intensity, hue, proline, total_phenols
selected_features = [
    'alcohol',
    'flavanoids',
    'color_intensity',
    'hue',
    'proline',
    'total_phenols'
]

print("\n✅ Selected Features (6 out of 11):")
for i, feat in enumerate(selected_features, 1):
    print(f"   {i}. {feat}")

# Create working dataframe
X = df[selected_features].copy()
y = df['cultivar'].copy()

print("\n📈 Dataset Information:")
print(f"Total samples: {len(X)}")
print(f"Features: {X.shape[1]}")
print(f"Classes: {len(np.unique(y))}")

# 3. Data Preprocessing

# a. Check for missing values
print("\n🔍 Checking for missing values...")
missing_values = X.isnull().sum()
print(missing_values)
if missing_values.sum() == 0:
    print("✓ No missing values found!")
else:
    print("⚠ Handling missing values...")
    X.fillna(X.median(), inplace=True)

# b. Display feature statistics
print("\n📊 Feature Statistics:")
print(X.describe())

# c. Target variable distribution
print("\n🎯 Target Variable Distribution:")
print(y.value_counts().sort_index())

# d. Feature Scaling (mandatory due to varying feature ranges)
print("\n⚖️ Performing Feature Scaling (StandardScaler)...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("✓ Features scaled successfully!")
print(f"Scaled data shape: {X_scaled.shape}")

# Display scaling statistics
print("\nScaling Statistics:")
print(f"Mean: {X_scaled.mean(axis=0)}")
print(f"Std: {X_scaled.std(axis=0)}")

# Save the scaler
joblib.dump(scaler, 'model/scaler.pkl')
print("✓ Scaler saved to model/scaler.pkl")

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📂 Data Split:")
print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")
print(f"Training class distribution:")
for i in range(len(wine_data.target_names)):
    count = (y_train == i).sum()
    print(f"  Class {i}: {count} samples")

# 4. Train the model using Random Forest Classifier
print("\n" + "=" * 70)
print("🌲 TRAINING RANDOM FOREST CLASSIFIER 🌲")
print("=" * 70)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\nModel Parameters:")
print(f"Number of trees: 200")
print(f"Max depth: 10")
print(f"Min samples split: 4")
print(f"Min samples leaf: 2")

model.fit(X_train, y_train)
print("\n✅ Model training completed!")

# Feature importance
print("\n🌟 Feature Importance:")
feature_importance = pd.DataFrame({
    'feature': selected_features,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print(feature_importance.to_string(index=False))

# 5. Evaluate the model
print("\n" + "=" * 70)
print("📊 MODEL EVALUATION")
print("=" * 70)

# Predictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Training Set Metrics
train_accuracy = accuracy_score(y_train, y_pred_train)
train_precision = precision_score(y_train, y_pred_train, average='weighted')
train_recall = recall_score(y_train, y_pred_train, average='weighted')
train_f1 = f1_score(y_train, y_pred_train, average='weighted')

print("\n📈 Training Set Performance:")
print(f"Accuracy:  {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Precision: {train_precision:.4f} (weighted)")
print(f"Recall:    {train_recall:.4f} (weighted)")
print(f"F1-Score:  {train_f1:.4f} (weighted)")

# Test Set Metrics
test_accuracy = accuracy_score(y_test, y_pred_test)
test_precision = precision_score(y_test, y_pred_test, average='weighted')
test_recall = recall_score(y_test, y_pred_test, average='weighted')
test_f1 = f1_score(y_test, y_pred_test, average='weighted')

print("\n📉 Test Set Performance:")
print(f"Accuracy:  {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"Precision: {test_precision:.4f} (weighted)")
print(f"Recall:    {test_recall:.4f} (weighted)")
print(f"F1-Score:  {test_f1:.4f} (weighted)")

# Macro-averaged metrics
test_precision_macro = precision_score(y_test, y_pred_test, average='macro')
test_recall_macro = recall_score(y_test, y_pred_test, average='macro')
test_f1_macro = f1_score(y_test, y_pred_test, average='macro')

print("\n📊 Test Set Performance (Macro-averaged):")
print(f"Precision: {test_precision_macro:.4f}")
print(f"Recall:    {test_recall_macro:.4f}")
print(f"F1-Score:  {test_f1_macro:.4f}")

# Confusion Matrix
print("\n📊 Confusion Matrix (Test Set):")
cm = confusion_matrix(y_test, y_pred_test)
print(cm)
print("\nInterpretation:")
for i, class_name in enumerate(wine_data.target_names):
    print(f"{class_name} (Class {i}):")
    print(f"  Correctly classified: {cm[i][i]}")
    print(f"  Misclassified: {cm[i].sum() - cm[i][i]}")

# Classification Report
print("\n📋 Detailed Classification Report:")
print(classification_report(y_test, y_pred_test, 
                          target_names=wine_data.target_names,
                          digits=4))

# Per-class accuracy
print("\n🎯 Per-Class Accuracy:")
for i, class_name in enumerate(wine_data.target_names):
    class_mask = y_test == i
    class_accuracy = accuracy_score(y_test[class_mask], y_pred_test[class_mask])
    print(f"{class_name}: {class_accuracy:.4f} ({class_accuracy*100:.2f}%)")

# 6. Save the trained model
print("\n" + "=" * 70)
print("💾 SAVING MODEL ARTIFACTS")
print("=" * 70)

joblib.dump(model, 'model/wine_cultivar_model.pkl')
print("✅ Model saved to model/wine_cultivar_model.pkl")

# Save metadata
metadata = {
    'feature_names': selected_features,
    'class_names': list(wine_data.target_names),
    'test_accuracy': test_accuracy,
    'test_precision_weighted': test_precision,
    'test_recall_weighted': test_recall,
    'test_f1_weighted': test_f1,
    'test_precision_macro': test_precision_macro,
    'test_recall_macro': test_recall_macro,
    'test_f1_macro': test_f1_macro,
    'feature_importance': feature_importance.to_dict('records')
}
joblib.dump(metadata, 'model/metadata.pkl')
print("✅ Metadata saved to model/metadata.pkl")

# 7. Demonstrate model reload and prediction
print("\n" + "=" * 70)
print("🔄 TESTING MODEL RELOAD")
print("=" * 70)

# Load the saved model and scaler
loaded_model = joblib.load('model/wine_cultivar_model.pkl')
loaded_scaler = joblib.load('model/scaler.pkl')
loaded_metadata = joblib.load('model/metadata.pkl')

print("✅ Model successfully reloaded!")
print("✅ Scaler successfully reloaded!")
print("✅ Metadata successfully reloaded!")

# Test prediction with sample data
print("\n🧪 Testing predictions with sample data...")
print("\n--- Test Case 1: Class 0 (class_0) ---")
sample_1 = [[13.5, 3.0, 5.5, 1.0, 1200, 2.5]]  # Example values
sample_1_scaled = loaded_scaler.transform(sample_1)
prediction_1 = loaded_model.predict(sample_1_scaled)
proba_1 = loaded_model.predict_proba(sample_1_scaled)

print(f"Input: {dict(zip(selected_features, sample_1[0]))}")
print(f"Predicted Class: {prediction_1[0]} ({loaded_metadata['class_names'][prediction_1[0]]})")
print(f"Probabilities:")
for i, class_name in enumerate(loaded_metadata['class_names']):
    print(f"  {class_name}: {proba_1[0][i]:.4f} ({proba_1[0][i]*100:.2f}%)")

print("\n--- Test Case 2: Class 1 (class_1) ---")
sample_2 = [[12.0, 2.0, 3.0, 0.8, 500, 1.8]]
sample_2_scaled = loaded_scaler.transform(sample_2)
prediction_2 = loaded_model.predict(sample_2_scaled)
proba_2 = loaded_model.predict_proba(sample_2_scaled)

print(f"Input: {dict(zip(selected_features, sample_2[0]))}")
print(f"Predicted Class: {prediction_2[0]} ({loaded_metadata['class_names'][prediction_2[0]]})")
print(f"Probabilities:")
for i, class_name in enumerate(loaded_metadata['class_names']):
    print(f"  {class_name}: {proba_2[0][i]:.4f} ({proba_2[0][i]*100:.2f}%)")

print("\n" + "=" * 70)
print("✨ MODEL DEVELOPMENT COMPLETE!")
print("=" * 70)
print("\n📝 Summary:")
print(f"• Algorithm: Random Forest Classifier")
print(f"• Features: {len(selected_features)}")
print(f"• Test Accuracy: {test_accuracy*100:.2f}%")
print(f"• Test F1-Score (weighted): {test_f1:.4f}")
print(f"• Model saved: model/wine_cultivar_model.pkl")
print(f"• Scaler saved: model/scaler.pkl")
print(f"• Metadata saved: model/metadata.pkl")
print("\n🍷 Next step: Run the Flask web application!")
print("=" * 70)