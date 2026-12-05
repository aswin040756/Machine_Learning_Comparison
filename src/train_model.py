
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, f1_score

def train_models(X_train, y_train):

    models = {
        "Logistic Regression": {
            "model": Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000))
            ]),
            "params": {
                "classifier__C": [0.1, 1, 10]
            }
        },
        "Decision Tree": {
            "model": DecisionTreeClassifier(random_state=42),
            "params": {
                "max_depth": [2, 3, 5, None],
                "min_samples_split": [2, 4]
            }
        },
        "Random Forest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                "n_estimators": [50, 100],
                "max_depth": [3, 5, None]
            }
        }
    }

    trained_models = {}

    scorer = make_scorer(f1_score, pos_label="Pass")

    for name, details in models.items():

        grid = GridSearchCV(
            details["model"],
            details["params"],
            cv=5,
            scoring=scorer,
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        trained_models[name] = grid.best_estimator_

        print("\nModel:", name)
        print("Best Parameters:", grid.best_params_)
        print("Best CV F1 Score:", round(grid.best_score_, 4))

    return trained_models
