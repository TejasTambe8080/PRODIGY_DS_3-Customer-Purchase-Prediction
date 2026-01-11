# STEP 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# STEP 2: Load dataset (FIXED separator)
df = pd.read_csv("bank.csv", sep=";")
print("Dataset Loaded Successfully")
print(df.head())
print("\nColumns:\n", df.columns)

# STEP 3: Encode categorical columns
label_encoder = LabelEncoder()

for column in df.columns:
    if df[column].dtype == 'object':
        df[column] = label_encoder.fit_transform(df[column])

print("\nData after encoding:")
print(df.head())

# STEP 4: Split features and target
X = df.drop("y", axis=1)
y = df["y"]

# STEP 5: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# STEP 6: Create Decision Tree model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    random_state=42
)

# STEP 7: Train model
model.fit(X_train, y_train)
print("\nModel trained successfully")

# STEP 8: Make predictions
y_pred = model.predict(X_test)

# STEP 9: Evaluate model
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# STEP 10: Visualize Decision Tree
plt.figure(figsize=(20,10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True
)
plt.show()
