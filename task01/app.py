
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
try:
    df = pd.read_csv('train.csv')
    print("--- Successfully loaded train.csv ---")
    print("--- First 5 Rows of the Dataset ---")
    print(df.head())
    print("\n" + "="*40 + "\n")
except FileNotFoundError:
    print("Error: 'train.csv' not found. Please make sure the file is in the correct directory.")
    exit()
df['GrLivArea'] = df['GrLivArea'].fillna(df['GrLivArea'].median())
df['BedroomAbvGr'] = df['BedroomAbvGr'].fillna(df['BedroomAbvGr'].median())
df['FullBath'] = df['FullBath'].fillna(df['FullBath'].median())
df['HalfBath'] = df['HalfBath'].fillna(df['HalfBath'].median())

df['TotalBathrooms'] = df['FullBath'] + 0.5 * df['HalfBath']
features = ['GrLivArea', 'BedroomAbvGr', 'TotalBathrooms']
X = df[features]
y = df['SalePrice'] 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")
print("\n" + "="*40 + "\n")

model = LinearRegression()
model.fit(X_train, y_train)

print("--- Model Details ---")
print(f"Intercept (base price): ${model.intercept_:,.2f}")
coefficients = pd.DataFrame(model.coef_, features, columns=['Coefficient'])
print("Coefficients (price change per unit increase in feature):")
print(coefficients)
print("\n" + "="*40 + "\n")
y_pred = model.predict(X_test)

predictions_df = pd.DataFrame({'Actual Price': y_test, 'Predicted Price': y_pred})
predictions_df['Difference'] = predictions_df['Actual Price'] - predictions_df['Predicted Price']
print("--- Predictions on Test Data (First 5) ---")
print(predictions_df.head())
print("\n" + "="*40 + "\n")
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("--- Model Performance ---")
print(f"Mean Squared Error (MSE): {mse:,.2f}")
print(f"R-squared (R²): {r2:.4f}")
print(f"Root Mean Squared Error (RMSE): {np.sqrt(mse):,.2f}")
print(f"\n* R-squared indicates that {r2:.2%} of the variance in house prices in the test set can be explained by our features.")
print(f"* The RMSE means the model's predictions are, on average, off by about ${np.sqrt(mse):,.2f}.")
print("\n" + "="*40 + "\n")
new_house = pd.DataFrame({
    'GrLivArea': [2200],
    'BedroomAbvGr': [3],
    'TotalBathrooms': [2.5]
})
new_house = new_house[features]

predicted_price = model.predict(new_house)
print("--- Prediction for a New House ---")
print(f"Details: {new_house.to_dict('records')[0]}")
print(f"Predicted Price: ${predicted_price[0]:,.2f}")
print("\n" + "="*40 + "\n")
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.7, edgecolors='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Actual vs. Predicted House Prices', fontsize=16)
plt.xlabel('Actual Prices ($)', fontsize=12)
plt.ylabel('Predicted Prices ($)', fontsize=12)
plt.grid(True)
plt.show()
