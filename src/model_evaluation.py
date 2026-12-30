#all model glcm_prnu
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
import warnings

from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# Try importing xgboost
try:
    from xgboost import XGBClassifier
    xgb_available = True
except ImportError:
    print("XGBoost is not installed. Skipping XGBoost.")
    xgb_available = False

# Step 1: Load the PRNU feature dataset
df = pd.read_csv(r"C:\Users\shahx\OneDrive\Documents\ML PROJECT\ML\merged_output.csv")

# Step 2: Separate features and labels
features = ['Mean', 'StdDev', 'Energy', 'Contrast', 'Homogeneity', 'Correlation']
X = df[features]
y = df['Manufacturer']  # Choose target: 'Manufacturer', 'Model', or 'Unit_ID'

# Step 3: Normalize features (StandardScaler)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Set up Stratified K-Fold cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Step 5: Define models and their parameters
models = {
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=3),
    "Support Vector Machine": SVC(kernel='rbf', C=1, gamma='scale'),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=42)
}
# Encode labels (important for classifiers like XGBoost)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)


if xgb_available:
    models["XGBoost"] = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, use_label_encoder=False, eval_metric='mlogloss', random_state=42)

# Step 6: Evaluate each model using 5-Fold Cross-Validation
print("Model Accuracy (5-Fold Cross-Validation):\n")
for name, model in models.items():
    scores = cross_val_score(model, X_scaled, y_encoded, cv=cv)
    print(f"{name:25s}: {scores.mean()*100:.2f}%")
from sklearn.model_selection import cross_validate

# Define which metrics you want to evaluate
scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']

# Loop through each model and evaluate using cross-validation
for name, model in models.items():
    scores = cross_validate(model, X_scaled, y_encoded, cv=cv, scoring=scoring)

    print(f"\n{name}")
    print(f"Accuracy:  {scores['test_accuracy'].mean() * 100:.2f}%")
    print(f"Precision: {scores['test_precision_macro'].mean() * 100:.2f}%")
    print(f"Recall:    {scores['test_recall_macro'].mean() * 100:.2f}%")
    print(f"F1-Score:  {scores['test_f1_macro'].mean() * 100:.2f}%")