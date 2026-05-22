import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
car = pd.read_csv('car data.csv')

# Features
X = car.drop('Selling_Price', axis=1)

# Target
y = car['Selling_Price']

# Categorical columns
categorical_features = [
    'Car_Name',
    'Fuel_Type',
    'Seller_Type',
    'Transmission'
]

# OneHotEncoder
onehot = OneHotEncoder(handle_unknown='ignore')

# Column Transformer
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', onehot, categorical_features)
    ],
    remainder='passthrough'
)

# Model
model = LinearRegression()

# Pipeline
pipe = Pipeline([
    ('preprocessor', preprocessor),
    ('model', model)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train model
pipe.fit(X_train, y_train)

# Save model
pickle.dump(pipe, open('car_price_model.pkl', 'wb'))

print("Model Trained Successfully")