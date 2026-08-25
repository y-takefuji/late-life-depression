"""
=====================================================================
Multi-class Feature Selection Pipeline
Dataset : RESULTS.xlsx
Target  : 'Severity' (multi-class: originally 0,1,2,3 -
           but after dropna, some classes may vanish e.g. class 0)
=====================================================================
Algorithms (independent, no mixing):
  1. RF
  2. RF-SHAP
  3. XGB
  4. XGB-SHAP
  5. GBM
  6. GBM-SHAP
  7. FA   (Feature Agglomeration)
  8. HVGS (Highly Variable "Gene" Selection - variance based)
  9. Spearman (spearmanr)
  10. LASSO (Linear LASSO - L1-regularized multinomial Logistic Regression)

Rules:
  - All data integers.
  - No plotting, no scaling/transformation/normalization.
  - Default hyperparameters for all models (LASSO: penalty="l1" is the
    defining hyperparameter that MUST be set explicitly, since sklearn's
    LogisticRegression default penalty is "l2"; all other params default).
  - SHAP (v0.48.0): use randomly selected 100 instances.
  - FA: strictly uses `fit()` only (no `transform()`, no `mean()`).
        Computes, PER FEATURE:
            cluster_distance_variance = mean variance of (feature - other
                features in the SAME cluster)
            variance = plain feature variance
        Both are min-max normalized, then combined:
            combined_score = 0.2 * cluster_distance_variance_norm
                            + 0.8 * variance_norm
        All features (regardless of which cluster they belong to) are
        placed into ONE table together with their cluster label, that
        table is SORTED ONCE by combined_score (descending), and the
        top-N features are taken directly from the head of that single
        global sorted table -> i.e. GLOBAL top-N selection across ALL
        clusters combined, NOT top-1-per-cluster.
  - HVGS: variance-based ranking.
  - Spearman: |correlation| with target via scipy.stats.spearmanr.
  - RF/XGB/GBM/LASSO: top5 selected from fullset -> 5-fold CV using own model.
  - FA/HVGS/Spearman: no built-in predictive model -> use RF for 5-fold CV.
  - Remove the single highest-ranked feature from fullset -> reduced set.
  - Re-fit selection method on reduced set -> select top4.
  - CV4 (4-fold) accuracy computed on top4 features
    (RF for FA/HVGS/Spearman; own model for RF/XGB/GBM/LASSO).
  - Summary table -> result.csv (3 significant digits).
=====================================================================
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import FeatureAgglomeration
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import spearmanr
import xgboost as xgb
import shap

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ---------------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------------
df = pd.read_excel("RESULTS.xlsx")

print("=== Initial dataset shape ===")
print(df.shape)

print("\n=== Initial target distribution (Severity) ===")
print(df["Severity"].value_counts().sort_index())

# ---------------------------------------------------------------
# 2. Remove instances with empty cells
# ---------------------------------------------------------------
df = df.dropna(axis=0, how="any").reset_index(drop=True)
df = df.astype(int)  # all data are integers

print("\n=== Dataset shape after removing empty cells ===")
print(df.shape)

print("\n=== Target distribution after cleaning (Severity) ===")
print(df["Severity"].value_counts().sort_index())

# ---------------------------------------------------------------
# 3. Split features / target
# ---------------------------------------------------------------
X = df.drop(columns=["Severity"])
y = df["Severity"]  # original labels, may only contain a subset e.g. {1,2,3}
feature_names = X.columns.tolist()

# ---- Label-encode target for XGBoost compatibility ----
le = LabelEncoder()
y_encoded = pd.Series(le.fit_transform(y), index=y.index)  # always 0..k-1

print("\n=== Label encoding map (original -> encoded) ===")
for orig, enc in zip(le.classes_, range(len(le.classes_))):
    print(f"  {orig} -> {enc}")

# Original class labels (sorted) - used for consistent F1 column naming
ORIGINAL_CLASSES = sorted(y.unique().tolist())

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv4 = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)

# ---------------------------------------------------------------
# 4. CV evaluation helper functions (own-model CV)
# ---------------------------------------------------------------
def _evaluate_predictions(y_true_original, y_pred_original):
    """Compute accuracy, macro-F1, and per-class F1 given ORIGINAL labels."""
    acc = accuracy_score(y_true_original, y_pred_original)
    macro_f1 = f1_score(
        y_true_original, y_pred_original,
        average="macro", labels=ORIGINAL_CLASSES, zero_division=0
    )
    per_class = f1_score(
        y_true_original, y_pred_original,
        average=None, labels=ORIGINAL_CLASSES, zero_division=0
    )
    per_class_dict = {
        f"F1_class_{cls}": round(float(score), 3)
        for cls, score in zip(ORIGINAL_CLASSES, per_class)
    }
    return round(float(acc), 3), round(float(macro_f1), 3), per_class_dict

def rf_cv_eval(X_sub, y_sub, cv):
    model = RandomForestClassifier(random_state=RANDOM_STATE)
    y_pred = cross_val_predict(model, X_sub, y_sub, cv=cv)
    return _evaluate_predictions(y_sub, y_pred)

def xgb_cv_eval(X_sub, y_sub, cv):
    model = xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="mlogloss")
    y_pred_encoded = cross_val_predict(model, X_sub, y_sub, cv=cv)
    y_true_original = le.inverse_transform(y_sub)
    y_pred_original = le.inverse_transform(y_pred_encoded)
    return _evaluate_predictions(y_true_original, y_pred_original)

def gbm_cv_eval(X_sub, y_sub, cv):
    model = GradientBoostingClassifier(random_state=RANDOM_STATE)
    y_pred = cross_val_predict(model, X_sub, y_sub, cv=cv)
    return _evaluate_predictions(y_sub, y_pred)

def lasso_cv_eval(X_sub, y_sub, cv):
    model = LogisticRegression(
        penalty="l1",
        solver="saga",
        multi_class="multinomial",
        random_state=RANDOM_STATE,
        max_iter=5000,
    )
    y_pred = cross_val_predict(model, X_sub, y_sub, cv=cv)
    return _evaluate_predictions(y_sub, y_pred)

# ---------------------------------------------------------------
# 5. Feature importance functions (fullset / reduced-set fitting)
# ---------------------------------------------------------------
def rf_importance(X_sub, y_sub):
    model = RandomForestClassifier(random_state=RANDOM_STATE)
    model.fit(X_sub, y_sub)
    return pd.Series(model.feature_importances_, index=X_sub.columns)

def _mean_abs_shap(shap_values):
    """Aggregate SHAP values across classes (multi-class) -> mean |SHAP| per feature."""
    if isinstance(shap_values, list):
        abs_vals = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    else:
        abs_vals = np.abs(shap_values)
        if abs_vals.ndim == 3:  # (n_samples, n_features, n_classes)
            abs_vals = abs_vals.mean(axis=2)
    return abs_vals.mean(axis=0)

def rf_shap_importance(X_sub, y_sub):
    model = RandomForestClassifier(random_state=RANDOM_STATE)
    model.fit(X_sub, y_sub)
    n_samples = min(100, X_sub.shape[0])
    X_sample = X_sub.sample(n=n_samples, random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    mean_abs_shap = _mean_abs_shap(shap_values)
    return pd.Series(mean_abs_shap, index=X_sub.columns)

def xgb_importance(X_sub, y_sub):
    model = xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="mlogloss")
    model.fit(X_sub, y_sub)
    return pd.Series(model.feature_importances_, index=X_sub.columns)

def xgb_shap_importance(X_sub, y_sub):
    model = xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="mlogloss")
    model.fit(X_sub, y_sub)
    n_samples = min(100, X_sub.shape[0])
    X_sample = X_sub.sample(n=n_samples, random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    mean_abs_shap = _mean_abs_shap(shap_values)
    return pd.Series(mean_abs_shap, index=X_sub.columns)

def gbm_importance(X_sub, y_sub):
    model = GradientBoostingClassifier(random_state=RANDOM_STATE)
    model.fit(X_sub, y_sub)
    return pd.Series(model.feature_importances_, index=X_sub.columns)

def gbm_shap_importance(X_sub, y_sub):
    model = GradientBoostingClassifier(random_state=RANDOM_STATE)
    model.fit(X_sub, y_sub)

    n_samples = min(100, X_sub.shape[0])
    X_sample = X_sub.sample(n=n_samples, random_state=RANDOM_STATE)

    explainer = shap.Explainer(model.predict_proba, X_sample)
    shap_values = explainer(X_sample)

    abs_vals = np.abs(shap_values.values)
    if abs_vals.ndim == 3:
        abs_vals = abs_vals.mean(axis=2)
    mean_abs_shap = abs_vals.mean(axis=0)

    return pd.Series(mean_abs_shap, index=X_sub.columns)

def fa_importance(X_sub, y_sub, n_clusters=5, return_table=False):
    """
    Feature Agglomeration importance using fit() ONLY (no transform, no mean).

    Logic (explicit global selection):
      1. fa.fit(X_sub) -> obtain fa.labels_ (cluster id per feature).
      2. For every feature, compute:
           cluster_distance_variance = mean_j[ var(feature - feature_j) ]
                                        over all OTHER features j in the
                                        SAME cluster (0.0 if singleton).
           variance = X_sub.var() (plain feature variance).
      3. Min-max normalize each of the two score vectors independently
         across ALL features (not per cluster).
      4. combined_score = 0.2 * cluster_distance_variance_norm
                         + 0.8 * variance_norm
      5. Build ONE table (fa_table) with columns:
           ["feature", "cluster", "cluster_distance_variance",
            "variance", "combined_score"]
         containing ALL features from ALL clusters together.
      6. Sort fa_table ONCE by "combined_score" descending -> this is
         the single GLOBAL ranking across every cluster combined.
      7. Top-N features are simply fa_table.head(N) of this global
         sorted table (done later in run_method via the returned
         combined_score Series) -> GLOBAL top-N, NOT top-1-per-cluster.

    Returns:
        pd.Series of combined_score indexed by feature name (for use in
        run_method's generic sort_values().head(N) logic), or if
        return_table=True, returns the full sorted fa_table DataFrame
        for inspection.
    """
    n_clusters = min(n_clusters, X_sub.shape[1])
    fa = FeatureAgglomeration(n_clusters=n_clusters)
    fa.fit(X_sub)  # fit() ONLY - no transform(), no mean()
    labels = fa.labels_

    cols = X_sub.columns
    variance = X_sub.var(axis=0)
    cluster_dist_var = pd.Series(0.0, index=cols, dtype=float)

    # ---- Step 2: cluster-distance variance per feature (within its own cluster) ----
    for cl in np.unique(labels):
        cluster_cols = [cols[i] for i, lab in enumerate(labels) if lab == cl]
        if len(cluster_cols) <= 1:
            for c in cluster_cols:
                cluster_dist_var[c] = 0.0
        else:
            for c in cluster_cols:
                other_cols = [oc for oc in cluster_cols if oc != c]
                diffs = [np.var(X_sub[c].values - X_sub[oc].values) for oc in other_cols]
                cluster_dist_var[c] = np.sum(diffs) / len(other_cols)

    # ---- Step 3: min-max normalization (across ALL features globally) ----
    var_norm = (variance - variance.min()) / (variance.max() - variance.min() + 1e-12)
    cdv_norm = (cluster_dist_var - cluster_dist_var.min()) / \
               (cluster_dist_var.max() - cluster_dist_var.min() + 1e-12)

    # ---- Step 4: combined score per feature ----
    combined_score = 0.8 * cdv_norm + 0.2 * var_norm

    # ---- Step 5 & 6: assemble ONE global table and sort ONCE ----
    fa_table = pd.DataFrame({
        "feature": cols,
        "cluster": labels,
        "cluster_distance_variance": cluster_dist_var.values,
        "variance": variance.values,
        "combined_score": combined_score.values,
    }).sort_values("combined_score", ascending=False).reset_index(drop=True)

    if return_table:
        return fa_table

    # Return combined_score as a Series indexed by feature name so that
    # run_method's generic `.sort_values(ascending=False).head(N)` logic
    # performs the GLOBAL top-N selection across all clusters combined.
    return pd.Series(fa_table["combined_score"].values, index=fa_table["feature"].values)

def hvgs_importance(X_sub, y_sub):
    """Highly Variable selection - based purely on variance. (y_sub unused)"""
    return X_sub.var(axis=0)

def spearman_importance(X_sub, y_sub):
    """Absolute Spearman correlation of each feature with target."""
    scores = {}
    for col in X_sub.columns:
        corr, _ = spearmanr(X_sub[col], y_sub)
        scores[col] = abs(corr) if not np.isnan(corr) else 0.0
    return pd.Series(scores)

def lasso_importance(X_sub, y_sub):
    model = LogisticRegression(
        penalty="l1",
        solver="saga",
        multi_class="multinomial",
        random_state=RANDOM_STATE,
        max_iter=5000,
    )
    model.fit(X_sub, y_sub)
    coef = np.atleast_2d(model.coef_)
    mean_abs_coef = np.mean(np.abs(coef), axis=0)
    return pd.Series(mean_abs_coef, index=X_sub.columns)

# ---------------------------------------------------------------
# 6. Method runner: fullset top5 -> CV5, reduced top4 -> CV4
#    For FA specifically: importance_fn (fa_importance) already returns
#    combined_score sorted/derived from ONE global table spanning ALL
#    clusters, so the generic sort_values().head(N) below performs a
#    GLOBAL top-N selection, never a per-cluster top-1 selection.
# ---------------------------------------------------------------
def run_method(method_name, importance_fn, cv_eval_fn, X_full, y_full, cv5, cv4):
    # ---- Fullset fit & top5 selection (global ranking) ----
    scores_full = importance_fn(X_full, y_full)
    ranked_full = scores_full.sort_values(ascending=False)
    top5 = ranked_full.head(5).index.tolist()

    X_top5 = X_full[top5]
    cv5_acc, cv5_macro_f1, cv5_per_class = cv_eval_fn(X_top5, y_full, cv5)

    # ---- Remove the single highest feature -> reduced dataset ----
    highest_feature = ranked_full.index[0]
    X_reduced = X_full.drop(columns=[highest_feature])

    # ---- Re-fit on reduced dataset & select top4 (global ranking again) ----
    scores_reduced = importance_fn(X_reduced, y_full)
    top4 = scores_reduced.sort_values(ascending=False).head(4).index.tolist()

    X_top4 = X_reduced[top4]
    cv4_acc, cv4_macro_f1, cv4_per_class = cv_eval_fn(X_top4, y_full, cv4)

    result = {
        "method": method_name,
        "CV5_accuracy": cv5_acc,
        "CV5_macroF1": cv5_macro_f1,
    }
    for k, v in cv5_per_class.items():
        result[f"CV5_{k}"] = v

    result["CV4_accuracy"] = cv4_acc
    result["CV4_macroF1"] = cv4_macro_f1
    for k, v in cv4_per_class.items():
        result[f"CV4_{k}"] = v

    result["top5_features"] = ", ".join(top5)
    result["top4_features"] = ", ".join(top4)

    return result

# ---------------------------------------------------------------
# 7. Run all 10 algorithms independently
# ---------------------------------------------------------------
results = []

# --- RF-based (own model CV, original labels y) ---
results.append(run_method("RF",       rf_importance,      rf_cv_eval,  X, y, cv5, cv4))
results.append(run_method("RF-SHAP",  rf_shap_importance, rf_cv_eval,  X, y, cv5, cv4))

# --- XGB-based (own model CV, MUST use label-encoded y_encoded) ---
results.append(run_method("XGB",      xgb_importance,      xgb_cv_eval, X, y_encoded, cv5, cv4))
results.append(run_method("XGB-SHAP", xgb_shap_importance, xgb_cv_eval, X, y_encoded, cv5, cv4))

# --- GBM-based (own model CV, original labels y) ---
results.append(run_method("GBM",      gbm_importance,      gbm_cv_eval, X, y, cv5, cv4))
results.append(run_method("GBM-SHAP", gbm_shap_importance, gbm_cv_eval, X, y, cv5, cv4))

# --- No built-in predictive model -> RF used for CV (original labels y) ---
results.append(run_method("FA",       fa_importance,       rf_cv_eval,  X, y, cv5, cv4))
results.append(run_method("HVGS",     hvgs_importance,     rf_cv_eval,  X, y, cv5, cv4))
results.append(run_method("Spearman", spearman_importance, rf_cv_eval,  X, y, cv5, cv4))

# --- LASSO-based (own model CV, original labels y - no encoding needed) ---
results.append(run_method("LASSO",    lasso_importance,    lasso_cv_eval, X, y, cv5, cv4))

# ---------------------------------------------------------------
# 8. Build summary table and save
# ---------------------------------------------------------------
cv5_f1_cols = [f"CV5_F1_class_{cls}" for cls in ORIGINAL_CLASSES]
cv4_f1_cols = [f"CV4_F1_class_{cls}" for cls in ORIGINAL_CLASSES]

column_order = (
    ["method", "CV5_accuracy", "CV5_macroF1"] + cv5_f1_cols +
    ["CV4_accuracy", "CV4_macroF1"] + cv4_f1_cols +
    ["top5_features", "top4_features"]
)

summary_df = pd.DataFrame(results, columns=column_order)

summary_df.to_csv("result.csv", index=False)

print("\n=== Summary Table ===")
print(summary_df.to_string(index=False))
