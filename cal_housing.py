# lesson3_decision_tree.py
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

# --- 1. Load and split ---
housing = fetch_california_housing()
X, y = housing.data, housing.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- 2. Experiment with different depths ---
print(f"{'Depth':<10} {'Train R²':<15} {'Test R²':<15} {'Diagnosis'}")
print("-" * 55)

depths = [1, 2, 3, 5, 8, 10, 15, 20, None]

for depth in depths:
    model = DecisionTreeRegressor(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)

    train_r2 = r2_score(y_train, model.predict(X_train))
    test_r2 = r2_score(y_test, model.predict(X_test))
    gap = train_r2 - test_r2

    if gap < 0.05:
        diagnosis = "Good fit"
    elif gap < 0.15:
        diagnosis = "Slight overfit"
    else:
        diagnosis = "OVERFIT"

    depth_label = str(depth) if depth is not None else "None (full)"
    print(f"{depth_label:<10} {train_r2:<15.4f} {test_r2:<15.4f} {diagnosis}")

# --- 3. Train the best model properly ---
best_model = DecisionTreeRegressor(max_depth=5, random_state=42)
best_model.fit(X_train, y_train)

print(f"\nBest model (depth=5) Test R²: {r2_score(y_test, best_model.predict(X_test)):.4f}")
print(f"Compare — Linear Regression was: ~0.5758")

# --- 4. Feature importance ---
print("\n--- Feature Importances (Decision Tree) ---")
importances = best_model.feature_importances_
for name, imp in sorted(zip(housing.feature_names, importances),
                         key=lambda x: x[1], reverse=True):
    bar = "█" * int(imp * 50)
    print(f"  {name:<15} {imp:.4f}  {bar}")
