import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

# Generate synthetic logistics data
np.random.seed(42)
n_samples = 100

data = {
    'Order_Quantity': np.random.randint(10, 100, n_samples),
    'Lead_Time': np.random.randint(1, 30, n_samples),
    'Transportation_Cost': np.random.randint(50, 500, n_samples),
    'Distance': np.random.randint(100, 1000, n_samples),
    'Supplier_Reliability': np.random.rand(n_samples),
    'Demand_Fluctuation': np.random.rand(n_samples),
    'Bottleneck_Risk': np.random.rand(n_samples) # Target variable (0 to 1, higher means higher risk)
}

df = pd.DataFrame(data)

# Explore the data (optional, but good practice)
# print(df.describe())
# sns.pairplot(df)
# plt.show()

# Prepare the data for machine learning
X = df[['Order_Quantity', 'Lead_Time', 'Transportation_Cost', 'Distance', 'Supplier_Reliability', 'Demand_Fluctuation']]
y = df['Bottleneck_Risk']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest Regressor model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# Feature Importance
feature_importances = model.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})
importance_df = importance_df.sort_values('Importance', ascending=False)

print("\nFeature Importances:")
print(importance_df)

# Recommendations based on feature importance (example)
print("\nRecommendations:")
if importance_df['Feature'][0] == 'Lead_Time':
    print("- Focus on reducing lead times by negotiating better contracts with suppliers or optimizing transportation routes.")
elif importance_df['Feature'][0] == 'Demand_Fluctuation':
    print("- Implement better demand forecasting techniques to anticipate fluctuations and adjust inventory levels accordingly.")
elif importance_df['Feature'][0] == 'Supplier_Reliability':
    print("- Diversify suppliers or implement stricter quality control measures to improve supplier reliability.")
else:
    print("- Analyze the most important factors contributing to bottleneck risk and implement targeted mitigation strategies.")

# Visualize predictions vs actual
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Bottleneck Risk")
plt.ylabel("Predicted Bottleneck Risk")
plt.title("Actual vs Predicted Bottleneck Risk")
plt.plot([0, 1], [0, 1], 'r--')  # Add a diagonal line for reference
plt.show()