import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

def train(train_scaled):
    os.makedirs("artifacts", exist_ok=True)
    X_train = train_scaled.drop("Transported", axis=1)
    y_train = train_scaled["Transported"]

    baseline = LogisticRegression(max_iter=1000)
    baseline.fit(X_train, y_train)
    print("Baseline model trained.")

    param_grid = {
        'C': [0.01, 0.1, 1, 10],
        'solver': ['lbfgs', 'liblinear']
    }
    
    print("Optimizing hyperparameters")
    grid_search = GridSearchCV(
        LogisticRegression(max_iter=1000), 
        param_grid, 
        cv=5, 
        scoring='accuracy'
    )
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"Best Params: {grid_search.best_params_}")
    print(f'Best Cv: {grid_search.best_score_:.4f}')

    joblib.dump(best_model, "artifacts/model.pkl")
    return best_model

if __name__ == "__main__":
    train(None)

