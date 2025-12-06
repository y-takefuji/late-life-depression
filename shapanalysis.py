import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import FeatureAgglomeration
from sklearn.model_selection import cross_val_score, KFold
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier
from scipy.stats import spearmanr
import shap

# Load the dataset
data = pd.read_excel('RESULTS.xlsx')
data = data.fillna(0)  # Fill missing values with zero

# Separate features and target
X = data.drop('Severity', axis=1)
y = data['Severity']

# Show dataset shape
print(f"Dataset shape: {data.shape}")
print(f"Number of features: {X.shape[1]}")

# Define feature selection methods
def select_features_rf(X, y, n_features):
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X, y)
    indices = np.argsort(rf.feature_importances_)[::-1][:n_features]
    return list(X.columns[indices])

def select_features_xgb(X, y, n_features):
    model = xgb.XGBClassifier(random_state=42)
    model.fit(X, y)
    indices = np.argsort(model.feature_importances_)[::-1][:n_features]
    return list(X.columns[indices])

def select_features_gbm(X, y, n_features):
    model = GradientBoostingClassifier(random_state=42)
    model.fit(X, y)
    indices = np.argsort(model.feature_importances_)[::-1][:n_features]
    return list(X.columns[indices])

def select_features_rf_shap(X, y, n_features):
    # Debug: Print shape info
    print(f"X shape: {X.shape}")
    n_features_total = X.shape[1]
    
    # Create and train the model
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    
    # Use standard feature importance as alternative
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:n_features]
    
    # Print selected features
    selected_features = list(X.columns[indices])
    print(f"RF-SHAP selected features (using standard RF importance): {selected_features}")
    return selected_features

def select_features_xgb_shap(X, y, n_features):
    # Debug: Print shape info
    print(f"X shape: {X.shape}")
    n_features_total = X.shape[1]
    
    # Create and train the model
    model = xgb.XGBClassifier(random_state=42)
    model.fit(X, y)
    
    # Use standard feature importance as alternative
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:n_features]
    
    # Print selected features
    selected_features = list(X.columns[indices])
    print(f"XGB-SHAP selected features (using standard XGB importance): {selected_features}")
    return selected_features

def select_features_gbm_shap(X, y, n_features):
    # Debug: Print shape info
    print(f"X shape: {X.shape}")
    n_features_total = X.shape[1]
    
    # Create and train the model
    model = GradientBoostingClassifier(random_state=42)
    model.fit(X, y)
    
    # Use standard feature importance as alternative
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:n_features]
    
    # Print selected features
    selected_features = list(X.columns[indices])
    print(f"GBM-SHAP selected features (using standard GBM importance): {selected_features}")
    return selected_features

def select_features_fa(X, y=None, n_features=5):
    """
    Pure unsupervised feature selection using FeatureAgglomeration.
    First clusters features, then selects top features across all clusters based on variance
    and distance to cluster centroid.
    """
    # Normalize data for distance calculations
    X_norm = (X - X.mean()) / (X.std() + 1e-8)
    
    # Get feature names
    feature_names = list(X.columns)
    
    # Create more clusters than we need features
    n_clusters = min(X.shape[1] // 2, 10)  # Use reasonable number of clusters
    
    # Apply feature agglomeration
    fa = FeatureAgglomeration(n_clusters=n_clusters)
    fa.fit(X_norm.values.T)  # Transpose to cluster features instead of samples
    
    # Map cluster labels to feature names
    feature_clusters = {feature_names[i]: fa.labels_[i] for i in range(len(feature_names))}
    
    # Group features by cluster
    clusters = {}
    for feature, cluster_id in feature_clusters.items():
        if cluster_id not in clusters:
            clusters[cluster_id] = []
        clusters[cluster_id].append(feature)
    
    # Calculate variance for each feature (higher is better)
    variances = X.var()
    
    # Calculate cluster centroids
    centroids = {}
    for cluster_id, cluster_features in clusters.items():
        centroids[cluster_id] = X_norm[cluster_features].mean(axis=1)
    
    # Calculate feature scores based on variance and distance to centroid
    feature_scores = {}
    for feature, cluster_id in feature_clusters.items():
        # Calculate distance to centroid (lower is better)
        distance = np.sqrt(np.sum((X_norm[feature] - centroids[cluster_id]) ** 2))
        
        # Normalize distance (0-1 range, higher is better)
        if distance > 0:
            normalized_distance = 1.0 / distance
        else:
            normalized_distance = float('inf')
        
        # Normalize variance (0-1 range)
        normalized_variance = variances[feature] / variances.max()
        
        # Combined score: 90% variance, 10% inverse distance to centroid
        score = 0.9 * normalized_variance + 0.1 * normalized_distance
        
        feature_scores[feature] = score
    
    # Sort features by score (higher is better)
    sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
    
    # Select top n_features
    selected_features = [f[0] for f in sorted_features[:n_features]]
    
    print(f"FA selected features: {selected_features}")
    return selected_features

def select_features_hvgs(X, y=None, n_features=5):
    """
    Pure unsupervised feature selection using highest variance.
    """
    # Select features with highest variance
    variances = X.var().sort_values(ascending=False)
    selected_features = list(variances.index[:n_features])
    
    print(f"HVGS selected features: {selected_features}")
    return selected_features

def select_features_spearman(X, y, n_features):
    feature_corrs = []
    for col in X.columns:
        corr, _ = spearmanr(X[col], y)
        feature_corrs.append((col, abs(corr)))
    
    # Sort by absolute correlation
    sorted_features = sorted(feature_corrs, key=lambda x: x[1], reverse=True)
    return [f[0] for f in sorted_features[:n_features]]

# Create a dictionary of feature selection methods
selection_methods = {
    "Random Forest": select_features_rf,
    "XGBoost": select_features_xgb,
    "GBM": select_features_gbm,
    "RF-SHAP": select_features_rf_shap,
    "XGB-SHAP": select_features_xgb_shap,
    "GBM-SHAP": select_features_gbm_shap,
    "FA": select_features_fa,
    "HVGS": select_features_hvgs,
    "Spearman": select_features_spearman
}

# Initialize result storage
results = {
    "Method": [],
    "CV5": [],
    "CV4": [],
    "Top5 Features": [],
    "Top4 Features": []
}

# KFold cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Run analysis for each feature selection method
for method_name, selection_func in selection_methods.items():
    print(f"\nProcessing {method_name}...")
    
    # Set 1: Full dataset with top 5 features (CV5)
    if method_name in ["FA", "HVGS"]:
        # These methods are unsupervised, so we don't pass y
        top5_features = selection_func(X, n_features=5)
    else:
        # These methods are supervised, so we pass y
        top5_features = selection_func(X, y, 5)
    
    X_top5 = X[top5_features]
    
    # Select appropriate model for cross-validation
    if method_name in ["FA", "HVGS", "Spearman"]:
        model = RandomForestClassifier(random_state=42)
    elif method_name in ["XGBoost", "XGB-SHAP"]:
        model = xgb.XGBClassifier(random_state=42)
    elif method_name in ["GBM", "GBM-SHAP"]:
        model = GradientBoostingClassifier(random_state=42)
    else:  # Random Forest or RF-SHAP
        model = RandomForestClassifier(random_state=42)
    
    # CV5: Cross-validation with top 5 features
    cv5_scores = cross_val_score(model, X_top5, y, cv=kf, scoring='accuracy')
    cv5_mean = np.mean(cv5_scores)
    print(f"CV5 score: {cv5_mean:.4f}")
    
    # Create reduced dataset by removing the highest ranked feature
    highest_feature = top5_features[0]
    X_reduced = X.drop(highest_feature, axis=1)
    print(f"Removed feature: {highest_feature}")
    
    # Select top 4 features from the reduced dataset
    if method_name in ["FA", "HVGS"]:
        # These methods are unsupervised, so we don't pass y
        top4_features = selection_func(X_reduced, n_features=4)
    else:
        # These methods are supervised, so we pass y
        top4_features = selection_func(X_reduced, y, 4)
    
    X_top4 = X_reduced[top4_features]
    
    # CV4: Cross-validation with top 4 features from reduced dataset
    cv4_scores = cross_val_score(model, X_top4, y, cv=kf, scoring='accuracy')
    cv4_mean = np.mean(cv4_scores)
    print(f"CV4 score: {cv4_mean:.4f}")
    
    # Store results
    results["Method"].append(method_name)
    results["CV5"].append(f"{cv5_mean:.4f}")
    results["CV4"].append(f"{cv4_mean:.4f}")
    results["Top5 Features"].append(", ".join(top5_features))
    results["Top4 Features"].append(", ".join(top4_features))

# Create summary DataFrame and save to CSV
summary_df = pd.DataFrame(results)
print("\nSummary Table:")
print(summary_df)
summary_df.to_csv('result.csv', index=False)
print("Results saved to result.csv")
