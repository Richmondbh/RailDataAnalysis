import pandas as pd
import numpy as np

# Loading the three trail files
trail1 = pd.read_csv('Trail1_extracted_features_acceleration_m1ai1-1.csv')
trail2 = pd.read_csv('Trail2_extracted_features_acceleration_m1ai1.csv')
trail3 = pd.read_csv('Trail3_extracted_features_acceleration_m2ai0.csv')

# Combining into one dataset
df = pd.concat([trail1, trail2, trail3], ignore_index=True)
print(f"Combined dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Remove columns 
columns_to_remove = ['start_time', 'axle', 'cluster', 'tsne_1', 'tsne_2']

# Only drop columns that exist (cluster, tsne_1, tsne_2 only exist in Trail3)
df = df.drop(columns=[col for col in columns_to_remove if col in df.columns])
print(f"Shape after removing columns: {df.shape}")
print(f"Remaining columns: {list(df.columns)}")

# Replacing 'normal' with 0, everything else with 1
df['event'] = df['event'].apply(lambda x: 0 if x == 'normal' else 1)
print(f"\nEvent distribution:")
print(df['event'].value_counts())

from sklearn.preprocessing import MinMaxScaler

# Separate features and target
X = df.drop(columns=['event'])
y = df['event']

# Normalize features using Min-Max scaling (scales values between 0 and 1)
scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

print("Normalization complete.")
print(f"Feature matrix shape: {X_scaled.shape}")
print(f"\nSample of normalized data:")
print(X_scaled.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Train SVM model
svm_model = SVC(kernel='rbf', random_state=42)
svm_model.fit(X_train, y_train)

# Predict on test set
y_pred = svm_model.predict(X_test)

# Evaluate
accuracy_split = accuracy_score(y_test, y_pred)
print(f"SVM Accuracy (80/20 split): {accuracy_split:.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Normal (0)', 'Event (1)']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Event'],
            yticklabels=['Normal', 'Event'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - SVM (80/20 Split)')
plt.tight_layout()
plt.savefig('confusion_matrix_split.png', dpi=150)
plt.show()

from sklearn.model_selection import cross_val_score

# 5-Fold Cross-Validation on the training set
cv_scores = cross_val_score(SVC(kernel='rbf', random_state=42), X_train, y_train, cv=5, scoring='accuracy')

print(f"5-Fold CV Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f}")
print(f"Standard Deviation: {cv_scores.std():.4f}")

# Bar chart comparison
methods = ['80/20 Split', '5-Fold CV (Mean)']
accuracies = [accuracy_split, cv_scores.mean()]

plt.figure(figsize=(6, 4))
bars = plt.bar(methods, accuracies, color=['steelblue', 'coral'], width=0.5)
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{acc:.4f}', ha='center', fontsize=11)
plt.ylim(0, 1.1)
plt.ylabel('Accuracy')
plt.title('SVM: 80/20 Split vs 5-Fold Cross-Validation')
plt.tight_layout()
plt.savefig('split_vs_cv_comparison.png', dpi=150)
plt.show()

# Calculate correlation of each feature with the target
correlations = X_scaled.copy()
correlations['event'] = y.values
corr_with_target = correlations.corr()['event'].drop('event').abs().sort_values(ascending=False)

print("Feature correlations with target (absolute values):")
print(corr_with_target)

# Select features with correlation above a threshold
threshold = 0.1
selected_pearson = corr_with_target[corr_with_target > threshold].index.tolist()
print(f"\nSelected features (correlation > {threshold}): {selected_pearson}")

# Visualise
plt.figure(figsize=(10, 5))
corr_with_target.plot(kind='bar', color='steelblue')
plt.axhline(y=threshold, color='red', linestyle='--', label=f'Threshold = {threshold}')
plt.ylabel('Absolute Correlation')
plt.title('Pearson Correlation of Features with Target')
plt.legend()
plt.tight_layout()
plt.savefig('pearson_correlation.png', dpi=150)
plt.show()

from sklearn.feature_selection import RFE

# Use SVM as the estimator for RFE
svm_for_rfe = SVC(kernel='linear', random_state=42)
rfe = RFE(estimator=svm_for_rfe, n_features_to_select=8, step=1)
rfe.fit(X_train, y_train)

# Get selected features
selected_rfe = X_train.columns[rfe.support_].tolist()
print(f"RFE Selected Features: {selected_rfe}")

# Show ranking of all features
rfe_ranking = pd.DataFrame({
    'Feature': X_train.columns,
    'Ranking': rfe.ranking_
}).sort_values('Ranking')
print(f"\nFeature Rankings (1 = selected):")
print(rfe_ranking.to_string(index=False))

from sklearn.linear_model import LassoCV

# Fit LASSO with cross-validation to find the best regularisation strength
lasso = LassoCV(cv=5, random_state=42, max_iter=10000)
lasso.fit(X_train, y_train)

# Get feature importance (absolute coefficients)
lasso_importance = pd.Series(np.abs(lasso.coef_), index=X_train.columns).sort_values(ascending=False)
print("LASSO Feature Importances (absolute coefficients):")
print(lasso_importance)

# Select features with non-zero coefficients
selected_lasso = lasso_importance[lasso_importance > 0].index.tolist()
print(f"\nSelected features (non-zero coefficients): {selected_lasso}")

# Visualise
plt.figure(figsize=(10, 5))
lasso_importance.plot(kind='bar', color='teal')
plt.ylabel('Absolute Coefficient')
plt.title('LASSO Feature Importances')
plt.tight_layout()
plt.savefig('lasso_importance.png', dpi=150)
plt.show()

from sklearn.ensemble import RandomForestClassifier

# Train a Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Get feature importances
rf_importance = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("Random Forest Feature Importances:")
print(rf_importance)

# Select top features (importance > mean importance)
mean_importance = rf_importance.mean()
selected_rf = rf_importance[rf_importance > mean_importance].index.tolist()
print(f"\nSelected features (above mean importance): {selected_rf}")

# Visualise
plt.figure(figsize=(10, 5))
rf_importance.plot(kind='bar', color='darkorange')
plt.axhline(y=mean_importance, color='red', linestyle='--', label=f'Mean = {mean_importance:.4f}')
plt.ylabel('Importance Score')
plt.title('Random Forest Feature Importances')
plt.legend()
plt.tight_layout()
plt.savefig('rf_importance.png', dpi=150)
plt.show()

# Compare all methods
print("=" * 60)
print("FEATURE SELECTION SUMMARY")
print("=" * 60)
print(f"\n1. Pearson Correlation: {selected_pearson}")
print(f"2. RFE:                {selected_rfe}")
print(f"3. LASSO:              {selected_lasso}")
print(f"4. Random Forest:      {selected_rf}")

# Find features selected by at least 2 methods
from collections import Counter
all_selected = selected_pearson + selected_rfe + selected_lasso + selected_rf
feature_counts = Counter(all_selected)
consensus_features = [f for f, count in feature_counts.items() if count >= 2]
print(f"\nConsensus features (selected by 2+ methods): {consensus_features}")

# Train SVM with ALL features
svm_all = SVC(kernel='rbf', random_state=42)
svm_all.fit(X_train, y_train)
acc_all = accuracy_score(y_test, svm_all.predict(X_test))

# Train SVM with CONSENSUS features only
X_train_selected = X_train[consensus_features]
X_test_selected = X_test[consensus_features]

svm_selected = SVC(kernel='rbf', random_state=42)
svm_selected.fit(X_train_selected, y_train)
acc_selected = accuracy_score(y_test, svm_selected.predict(X_test_selected))

print(f"SVM Accuracy with ALL features ({X_train.shape[1]}): {acc_all:.4f}")
print(f"SVM Accuracy with SELECTED features ({len(consensus_features)}): {acc_selected:.4f}")

# Comparison bar chart
plt.figure(figsize=(6, 4))
bars = plt.bar(['All Features', 'Selected Features'],
               [acc_all, acc_selected],
               color=['steelblue', 'coral'], width=0.5)
for bar, acc in zip(bars, [acc_all, acc_selected]):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{acc:.4f}', ha='center', fontsize=11)
plt.ylim(0, 1.1)
plt.ylabel('Accuracy')
plt.title('SVM Performance: All Features vs Selected Features')
plt.tight_layout()
plt.savefig('feature_selection_comparison.png', dpi=150)
plt.show()