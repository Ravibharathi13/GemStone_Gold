import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv(r"D:\python adv\Assignment2\gemstone.csv")

X = df.drop("price", axis=1)
y = df["price"]

cat_cols = ["cut", "color", "clarity"]

ct = ColumnTransformer([
    ("encoder", OneHotEncoder(handle_unknown="ignore"), cat_cols)
], remainder="passthrough")

X = ct.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Model Accuracy (R2 Score):", r2_score(y_test, pred))

new_gem = pd.DataFrame([{
    "id": 1001,
    "carat": 1.52,
    "cut": "Premium",
    "color": "F",
    "clarity": "VS2",
    "depth": 62.2,
    "table": 58.0,
    "x": 7.27,
    "y": 7.33,
    "z": 4.55
}])

new_data = ct.transform(new_gem)

predicted_price = model.predict(new_data)
print("Predicted Price:", predicted_price[0])
