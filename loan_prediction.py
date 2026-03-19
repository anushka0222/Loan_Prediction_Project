# Step 1: Import Libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Step 2: Load Dataset
data = pd.read_csv("loan_data.csv")

# Step 3: Explore Data
print(data.head())
print(data.isnull().sum())

# Step 4: Define Features and Target
X = data.drop(["default", "customer_id"], axis=1)
y = data["default"]

# Step 5: Train-Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Logistic Regression Model
from sklearn.linear_model import LogisticRegression
lr_model = LogisticRegression(max_iter=500)
lr_model.fit(X_train, y_train)

# Prediction and Accuracy
from sklearn.metrics import accuracy_score
y_pred_lr = lr_model.predict(X_test)
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))

# Step 7: Decision Tree Model
from sklearn.tree import DecisionTreeClassifier
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)

y_pred_dt = dt_model.predict(X_test)
print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))

# Step 8: Confusion Matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred_dt)
print("Confusion Matrix:\n", cm)

# Step 9: Feature Importance
feature_importance = pd.Series(dt_model.feature_importances_, index=X.columns)
print("\nFeature Importance:\n", feature_importance.sort_values(ascending=False))

# Step 10: Visualization
sns.countplot(x='default', data=data)
plt.title("Loan Default Distribution")
plt.show()