import pandas as pd

# LOAD DATA
df = pd.read_csv("train.csv")

# =====================
# DATA CLEANING
# =====================

# Remove unnecessary columns
df = df.drop(['Row ID', 'Order ID', 'Customer ID', 'Customer Name',
              'Product ID', 'Product Name', 'Postal Code'], axis=1)

# Fix date format
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)

# Remove duplicates
df = df.drop_duplicates()

# Remove outliers (IQR)
Q1 = df['Sales'].quantile(0.25)
Q3 = df['Sales'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df = df[(df['Sales'] >= lower_bound) & (df['Sales'] <= upper_bound)]

# =====================
# FEATURE ENGINEERING
# =====================

# Date features
df['Year'] = df['Order Date'].dt.year
df['Month'] = df['Order Date'].dt.month
df['Day'] = df['Order Date'].dt.day
df['DayOfWeek'] = df['Order Date'].dt.dayofweek

# Sort for time-based features
df = df.sort_values('Order Date')

# Lag feature
df['Lag_1'] = df['Sales'].shift(1)

# Rolling mean
df['Rolling_Mean_7'] = df['Sales'].rolling(window=7).mean()

# Remove nulls
df = df.dropna()

# Encode categorical variables
df = pd.get_dummies(df, columns=['Category', 'Region'], drop_first=True)

# =====================
# FINAL CHECK
# =====================

print("Final Shape:", df.shape)
print(df.columns)
#Drop ALL non-numeric columns BEFORE splitting
df = df.drop(['Order Date', 'Ship Date', 'Ship Mode', 'Segment', 
              'Country', 'City', 'State', 'Sub-Category'], axis=1)
# Split data
split_index = int(len(df) * 0.8)

train = df.iloc[:split_index]
test = df.iloc[split_index:]

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# Define X and y
X_train = train.drop('Sales', axis=1)
y_train = train['Sales']

X_test = test.drop('Sales', axis=1)
y_test = test['Sales']

# Train model
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
import numpy as np

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = mean_absolute_percentage_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("RMSE:", rmse)
print("MAPE:", mape)
print("R2 Score:", r2)

print(df.dtypes)

from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(random_state=42)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
import numpy as np

rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_mape = mean_absolute_percentage_error(y_test, rf_pred)
rf_r2 = r2_score(y_test, rf_pred)

print("Random Forest RMSE:", rf_rmse)
print("Random Forest MAPE:", rf_mape)
print("Random Forest R2:", rf_r2)

from sklearn.model_selection import RandomizedSearchCV

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf = RandomForestRegressor(random_state=42)

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=10,
    cv=3,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)

best_rf = random_search.best_estimator_

best_pred = best_rf.predict(X_test)

best_rmse = np.sqrt(mean_squared_error(y_test, best_pred))
best_mape = mean_absolute_percentage_error(y_test, best_pred)
best_r2 = r2_score(y_test, best_pred)

print("Tuned RMSE:", best_rmse)
print("Tuned MAPE:", best_mape)
print("Tuned R2:", best_r2)

from xgboost import XGBRegressor

xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5)

xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)

from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
import numpy as np

rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
mape_xgb = mean_absolute_percentage_error(y_test, y_pred_xgb)
r2_xgb = r2_score(y_test, y_pred_xgb)

print(f"XGBoost RMSE: {rmse_xgb}")
print(f"XGBoost MAPE: {mape_xgb}")
print(f"XGBoost R2: {r2_xgb}")

from xgboost import XGBRegressor

xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5)

xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)

rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
mape_xgb = mean_absolute_percentage_error(y_test, y_pred_xgb)
r2_xgb = r2_score(y_test, y_pred_xgb)

print(f"XGBoost RMSE: {rmse_xgb}")
print(f"XGBoost MAPE: {mape_xgb}")
print(f"XGBoost R2: {r2_xgb}")

#plot actual vs predicted
import matplotlib.pyplot as plt

plt.figure()

plt.plot(y_test.values, label='Actual Sales')
plt.plot(y_pred, label='Predicted Sales')

plt.title("Actual vs Predicted Sales")
plt.xlabel("Index")
plt.ylabel("Sales")
plt.legend()

plt.show()

#scatter plot
plt.figure()

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Scatter Plot")

plt.show()

#residual plot
residuals = y_test - y_pred

plt.figure()

plt.scatter(y_pred, residuals)

plt.axhline(y=0)

plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.title("Residual Plot")

plt.show()