import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# load dataset
data = pd.read_csv("data/insurance.csv")

# convert categorical columns to numbers
data = pd.get_dummies(data, drop_first=True)

# features and target
X = data.drop("charges", axis=1)
y = data["charges"]

# split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# train model
model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully!")