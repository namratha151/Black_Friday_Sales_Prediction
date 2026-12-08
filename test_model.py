
import joblib

data = joblib.load("model_prod.pkl")

print("Model:", data['model'])
print("\nScaler:", data['scaler'])
print("\nEncoder:", data['OHE'])
print("\nExpected Features:")
print(data['feature_columns'])

