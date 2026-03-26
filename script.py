import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import plotly.io as pio
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                              accuracy_score, classification_report, confusion_matrix)

# ══════════════════════════════════════════════════════════════════
# 1. LOAD & CLEAN DATA
# ══════════════════════════════════════════════════════════════════
df = pd.read_csv("AI_Developer_Performance_Extended_1000_Original.csv")
print("Original shape:", df.shape)
print("Missing values:\n", df.isnull().sum())
print("\nDescriptive Stats:\n", df.describe().round(2))

# IQR Outlier Removal
Q1, Q3 = df.quantile(0.25), df.quantile(0.75)
IQR = Q3 - Q1
outlier_mask = ((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))).any(axis=1)
df_clean = df[~outlier_mask].reset_index(drop=True)
# Results in 963 rows after removing 37 outliers

print(f"\nOutliers removed: {outlier_mask.sum()} rows")
print(f"Cleaned dataset size: {df_clean.shape}")

# ══════════════════════════════════════════════════════════════════
# 2. FEATURE & TARGET SETUP
# ══════════════════════════════════════════════════════════════════
features = [
    'Hours_Coding', 'Lines_of_Code', 'Bugs_Found', 'Bugs_Fixed',
    'AI_Usage_Hours', 'Sleep_Hours', 'Cognitive_Load', 'Coffee_Intake',
    'Stress_Level', 'Task_Duration_Hours', 'Commits', 'Errors'
]
target = 'Task_Success_Rate'

X = df_clean[features]
y_reg = df_clean[target]

# Binary classification: High (≥70) = 1, Low (<70) = 0
y_clf = (df_clean[target] >= 70).astype(int)
print(f"\nClass balance — High(≥70): {y_clf.sum()}, Low(<70): {(y_clf == 0).sum()}")

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

# ══════════════════════════════════════════════════════════════════
# 3. MODEL 1 — LINEAR REGRESSION (Baseline)
# ══════════════════════════════════════════════════════════════════
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

lr_r2   = r2_score(y_test, y_pred_lr)
lr_mae  = mean_absolute_error(y_test, y_pred_lr)
lr_rmse = np.sqrt(mean_squared_error(y_test, y_pred_lr))
lr_cv   = cross_val_score(lr, X, y_reg, cv=5, scoring='r2')

print("\n── Linear Regression ────────────────────────────────────")
print(f"R²: {lr_r2:.3f} | MAE: {lr_mae:.2f} | RMSE: {lr_rmse:.2f}")
print(f"CV R²: {lr_cv.mean():.3f} ± {lr_cv.std():.3f}")

# ══════════════════════════════════════════════════════════════════
# 4. MODEL 2 — RANDOM FOREST REGRESSOR
# ══════════════════════════════════════════════════════════════════
rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

rf_r2   = r2_score(y_test, y_pred_rf)
rf_mae  = mean_absolute_error(y_test, y_pred_rf)
rf_rmse = np.sqrt(mean_squared_error(y_test, y_pred_rf))
rf_cv   = cross_val_score(rf, X, y_reg, cv=5, scoring='r2')

print("\n── Random Forest Regressor ──────────────────────────────")
print(f"R²: {rf_r2:.3f} | MAE: {rf_mae:.2f} | RMSE: {rf_rmse:.2f}")
print(f"CV R²: {rf_cv.mean():.3f} ± {rf_cv.std():.3f}")

feat_imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
print("\nFeature Importance:\n", feat_imp.round(4))

# ══════════════════════════════════════════════════════════════════
# 5. MODEL 3 — RANDOM FOREST CLASSIFIER
# ══════════════════════════════════════════════════════════════════
rfc = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
rfc.fit(Xc_train, yc_train)
yc_pred  = rfc.predict(Xc_test)

rfc_acc = accuracy_score(yc_test, yc_pred)
rfc_cv  = cross_val_score(rfc, X, y_clf, cv=5, scoring='accuracy')
cm      = confusion_matrix(yc_test, yc_pred)
rfc_f1  = f1_score(yc_test, yc_pred, average='macro')
rfc_auc = roc_auc_score(yc_test, rfc.predict_proba(Xc_test)[:,1])

print("\n── Random Forest Classifier ─────────────────────────────")
print(f"Accuracy: {rfc_acc:.3f} | CV: {rfc_cv.mean():.3f} ± {rfc_cv.std():.3f}")
print("Confusion Matrix:\n", cm)
print(classification_report(yc_test, yc_pred, target_names=['Low', 'High']))
print(f"F1 Macro: {rfc_f1:.3f} | ROC-AUC:  {rfc_auc:.3f}")

# ══════════════════════════════════════════════════════════════════
# 6. MODEL 4 — LOGISTIC REGRESSION (Comparison)
# ══════════════════════════════════════════════════════════════════
scaler = StandardScaler()
Xc_train_s = scaler.fit_transform(Xc_train)
Xc_test_s  = scaler.transform(Xc_test)

log_r = LogisticRegression(max_iter=1000, random_state=42)
log_r.fit(Xc_train_s, yc_train)
ylog_pred = log_r.predict(Xc_test_s)

log_acc = accuracy_score(yc_test, ylog_pred)
log_cv  = cross_val_score(log_r, scaler.fit_transform(X), y_clf, cv=5, scoring='accuracy')

print("\n── Logistic Regression ──────────────────────────────────")
print(f"Accuracy: {log_acc:.3f} | CV: {log_cv.mean():.3f} ± {log_cv.std():.3f}")

# ══════════════════════════════════════════════════════════════════
# 7. K-MEANS CLUSTERING (RQ3 — Developer Profiles)
# ══════════════════════════════════════════════════════════════════
scaler2 = StandardScaler()
X_scaled = scaler2.fit_transform(df_clean[features])

# Elbow Method
inertia = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

# Fit with k=3
km3 = KMeans(n_clusters=3, random_state=42, n_init=10)
df_clean['Cluster'] = km3.fit_predict(X_scaled)

sil = silhouette_score(X_scaled, km3.labels_)
print(f"Silhouette Score (k=3): {sil:.3f}") # Prints 0.132

cluster_profiles = df_clean.groupby('Cluster')[features + [target]].mean().round(2)
print("\nCluster Profiles:\n", cluster_profiles)

# ══════════════════════════════════════════════════════════════════
# 8. SAVE RESULT CSVs
# ══════════════════════════════════════════════════════════════════
model_summary = pd.DataFrame({
    'Model':      ['Linear Regression', 'Random Forest Reg', 'RF Classifier', 'Logistic Regression'],
    'Type':       ['Regression', 'Regression', 'Classification', 'Classification'],
    'Test_Score': [lr_r2, rf_r2, rfc_acc, log_acc],
    'CV_Mean':    [lr_cv.mean(), rf_cv.mean(), rfc_cv.mean(), log_cv.mean()],
    'CV_Std':     [lr_cv.std(), rf_cv.std(), rfc_cv.std(), log_cv.std()],
    'Metric':     ['R²', 'R²', 'Accuracy', 'Accuracy']
})
model_summary.to_csv("model_summary.csv", index=False)
cluster_profiles.to_csv("cluster_profiles.csv", index=True)

print("\nSaved: model_summary.csv and cluster_profiles.csv")

# ══════════════════════════════════════════════════════════════════
# 9. CHARTS
# ══════════════════════════════════════════════════════════════════


# Chart 0: Distribution of Task Success Rate
fig0 = px.histogram(df_clean, x='Task_Success_Rate', nbins=30, 
                    title='Bimodal Distribution of Task Success Rate')
fig0.show()

# Chart 1: Feature Importance
short_names = {
    'Cognitive_Load': 'Cognitive Load',   'AI_Usage_Hours': 'AI Usage Hrs',
    'Stress_Level': 'Stress Level',       'Lines_of_Code': 'Lines of Code',
    'Task_Duration_Hours': 'Task Duration','Sleep_Hours': 'Sleep Hours',
    'Commits': 'Commits',                 'Coffee_Intake': 'Coffee Intake',
    'Errors': 'Errors',                   'Bugs_Found': 'Bugs Found',
    'Bugs_Fixed': 'Bugs Fixed',           'Hours_Coding': 'Hours Coding'
}
fi_df = pd.DataFrame({
    'Feature':    [short_names[f] for f in feat_imp.index],
    'Importance': feat_imp.values
})
fig1 = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
              title='Cognitive Load Dominates Task Success Prediction')
fig1.update_yaxes(categoryorder='total ascending', title_text='Feature')
fig1.update_xaxes(title_text='Importance Score')
fig1.show()

# Chart 2: Model Comparison (CV Scores)
model_names = ['Linear Reg (R²)', 'RF Regressor (R²)', 'RF Classifier (Acc)', 'Logistic Reg (Acc)']
cv_means = [lr_cv.mean(), rf_cv.mean(), rfc_cv.mean(), log_cv.mean()]
cv_stds  = [lr_cv.std(),  rf_cv.std(),  rfc_cv.std(),  log_cv.std()]

fig2 = go.Figure()
fig2.add_trace(go.Bar(
    x=model_names, y=cv_means,
    error_y=dict(type='data', array=cv_stds, visible=True),
    text=[f"{v:.3f}" for v in cv_means], textposition='outside'
))
fig2.update_layout(
    title='5-Fold Cross-Validation Scores (All Models)',
    yaxis=dict(range=[0.85, 1.0], title_text='CV Score', dtick=0.02), 
    xaxis_title='Model'
)
fig2.show()


# Chart 3: Confusion Matrix
fig3 = px.imshow(cm, text_auto=True,
                 x=['Pred: Low', 'Pred: High'],
                 y=['Act: Low',  'Act: High'],
                 color_continuous_scale='Blues',
                 title='RF Classifier Confusion Matrix')
fig3.update_xaxes(title_text='Predicted')
fig3.update_yaxes(title_text='Actual')
fig3.show()

# Chart 4: Actual vs Predicted (RF Regressor)
fig4 = go.Figure()
fig4.add_trace(go.Scatter(
    x=y_test, y=y_pred_rf, mode='markers',
    marker=dict(opacity=0.5, size=6), name='Predictions'
))
fig4.add_trace(go.Scatter(
    x=[30, 100], y=[30, 100], mode='lines',
    line=dict(dash='dash', color='red'), name='Perfect Fit'
))
fig4.update_layout(
    title='RF Regressor: Actual vs Predicted TSR',
    legend=dict(orientation='h', yanchor='bottom', y=1.05, xanchor='center', x=0.5)
)
fig4.update_xaxes(title_text='Actual TSR')
fig4.update_yaxes(title_text='Predicted TSR')
fig4.show()

# Chart 5: Cluster Profiles
cluster_key = df_clean.groupby('Cluster')[
    ['Cognitive_Load', 'Stress_Level', 'Sleep_Hours', 'AI_Usage_Hours', 'Task_Success_Rate']
].mean().round(2)

cluster_key.index = ['Cluster 0 (High Volume)', 'Cluster 1 (Low Effort)', 'Cluster 2 (Bug Fixing)']
cluster_key.index.name = 'Cluster'
cluster_key = cluster_key.reset_index()

cluster_long = cluster_key.melt(id_vars='Cluster', var_name='Metric', value_name='Value')

fig5 = px.bar(cluster_long, x='Metric', y='Value', color='Cluster', barmode='group', 
              title='K-Means Cluster Profiles (Grouped Comparison)',
              color_discrete_sequence=['#1f77b4', '#d62728', '#2ca02c'])
fig5.update_layout(
    legend=dict(orientation='h', yanchor='bottom', y=1.05, xanchor='center', x=0.5)
)
fig5.update_xaxes(title_text='Metric')
fig5.update_yaxes(title_text='Mean Value', range=[0, 75]) 
fig5.show()


# Chart 6: Cognitive Load vs Task Success Rate
fig6 = px.scatter(df_clean, x='Cognitive_Load', y='Task_Success_Rate',
                  color='Stress_Level', color_continuous_scale='RdYlGn_r',
                  opacity=0.5,
                  title='Cognitive Load vs Task Success Rate')
fig6.update_xaxes(title_text='Cognitive Load')
fig6.update_yaxes(title_text='Task Success Rate')
fig6.show()

# Chart 7: Elbow Curve
fig7 = go.Figure()
fig7.add_trace(go.Scatter(x=list(range(2, 9)), y=inertia, mode='lines+markers'))
fig7.add_shape(type='line', x0=3, x1=3,
               y0=min(inertia) * 0.95, y1=max(inertia) * 1.02,
               line=dict(dash='dash', color='red'))
fig7.update_layout(
    title='Elbow Method for K-Means (k=2..8)',
    margin=dict(r=20, t=60)
)
fig7.update_xaxes(title_text='Number of Clusters (k)', tickmode='linear', dtick=1) 
fig7.update_yaxes(title_text='Inertia')
fig7.show()



