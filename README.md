# Implementation-of-Decision-Tree-Regressor-Model-for-Predicting-the-Salary-of-the-Employee

## AIM:
To write a program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1.Import necessary Python libraries
2.Load the dataset from a CSV file
3. Define the feature columns X
4. Split the dataset into training and testing sets
5. Train the Model
6. Make a prediction on a sample input

## Program:
```
/*
Program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.
Developed by: SOMESHWAR K
RegisterNumber: 212225060269 
*/
```
```

# Step 1: Import necessary libraries
import pandas as pd
from google.colab import files
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

# Step 2: Upload dataset
uploaded = files.upload()
data = pd.read_csv(next(iter(uploaded)))

# Step 3: Display dataset information
print("Dataset Preview:")
print(data.head())

print("\nDataset Info:")
data.info()

print("\nMissing Values:")
print(data.isnull().sum())

# Step 4: Encode categorical variables
le = LabelEncoder()

if "Position" in data.columns:
    data["Position"] = le.fit_transform(data["Position"])

# Step 5: Define features and target
X = data[["Position", "Level"]]
y = data["Salary"]

# Step 6: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

# Step 7: Create Decision Tree Regressor
dt = DecisionTreeRegressor(random_state=2)

# Step 8: Train model
dt.fit(X_train, y_train)

# Step 9: Make predictions
y_pred = dt.predict(X_test)

# Step 10: Evaluate model
r2 = r2_score(y_test, y_pred)

print("\nR2 Score of the model:", round(r2, 2))

# Step 11: Sample prediction
sample = pd.DataFrame({
    "Position": [5],
    "Level": [6]
})

sample_prediction = dt.predict(sample)

print("\nPrediction for sample input [5, 6]:")
print(sample_prediction[0])
```

## Output:
<img width="512" height="596" alt="image" src="https://github.com/user-attachments/assets/8fdd1184-a8c1-4171-b384-744a42a4355a" />


## Result:
Thus the program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee is written and verified using python programming.
