from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import kagglehub
import os
import pandas as pd

path = kagglehub.dataset_download("abdulwadood11220/netflix-customer-churn-dataset")
print("Path to dataset files:", path)
print(os.listdir(path)) #netflix_customer_churn.csv
df = pd.read_csv(os.path.join(path , "netflix_customer_churn.csv"))

df["watch_hours"] = df["watch_hours"].astype(int)
df["monthly_fee"] = df["monthly_fee"].astype(int)
df["avg_watch_time_per_day"] = df["avg_watch_time_per_day"].astype(int)
df = df.drop(columns = ["customer_id","region","device","payment_method","number_of_profiles"])

X = df[['age', 'gender', 'subscription_type', 'watch_hours', 'last_login_days',
       'monthly_fee', 'avg_watch_time_per_day', 'favorite_genre']]
y = df['churned']

categorical_cols = X.select_dtypes(include=["object", "string"]).columns
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns

preprocessor = ColumnTransformer(
    transformers=[ #List of tuples (transformation rules)
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numeric_cols)         #("name","operation","column name")
    ])

pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)
print(predictions)