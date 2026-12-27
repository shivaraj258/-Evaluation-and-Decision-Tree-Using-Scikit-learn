"""
Week 04 practical: Evaluation and Decision Tree
Dataset: scikit-learn built-in Wine dataset (no external download).
Split: stratified 60% train / 20% development / 20% final test.
Model selection uses training-only cross-validation. The final test set is
used once, after configuration selection.
"""
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42

def main():
    data = load_wine()
    X, y = data.data, data.target
    class_names = data.target_names

    # Stratified 60/20/20 split: test is held aside before any tuning.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=RANDOM_STATE, stratify=y
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print("DATA / SPLIT")
    print(f"Dataset: Wine; samples={len(y)}; features={X.shape[1]}; classes={list(class_names)}")
    print(f"Split sizes: train={len(y_train)}, development={len(y_dev)}, test={len(y_test)}")
    print("Stratification: enabled for both split operations; random_state=42")

    print("\nDEPTH COMPARISON (training folds)")
    for depth in [1, 3, 5]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        scores = cross_validate(
            model, X_train, y_train, cv=cv, scoring="f1_macro",
            return_train_score=True
        )
        print(
            f"depth={depth}: mean_train_macro_f1={scores['train_score'].mean():.3f}, "
            f"mean_validation_macro_f1={scores['test_score'].mean():.3f}"
        )

    print("\nSHALLOW VS UNRESTRICTED TREE")
    for depth, label in [(1, "shallow"), (None, "unrestricted")]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        model.fit(X_train, y_train)
        train_score = f1_score(y_train, model.predict(X_train), average="macro")
        dev_score = f1_score(y_dev, model.predict(X_dev), average="macro")
        print(f"{label} (max_depth={depth}): train_macro_f1={train_score:.3f}, dev_macro_f1={dev_score:.3f}")

    print("\nGRID SEARCH (training folds only)")
    pipe = Pipeline([
        ("tree", DecisionTreeClassifier(random_state=RANDOM_STATE))
    ])
    param_grid = {
        "tree__max_depth": [1, 3, 5, None],
        "tree__min_samples_leaf": [1, 2, 4]
    }
    search = GridSearchCV(
        pipe, param_grid, cv=cv, scoring="f1_macro",
        return_train_score=True, refit=True
    )
    search.fit(X_train, y_train)
    print("Candidate results (mean CV macro F1):")
    results = search.cv_results_
    for params, mean_score in zip(results["params"], results["mean_test_score"]):
        print(f"{params}: {mean_score:.3f}")
    print("Selected configuration:", search.best_params_)
    print(f"Best training-fold macro F1: {search.best_score_:.3f}")

    selected = search.best_estimator_
    dev_pred = selected.predict(X_dev)
    print(f"Selected model development macro F1: {f1_score(y_dev, dev_pred, average='macro'):.3f}")

    # Final held-out evaluation: this is the only use of X_test/y_test.
    test_pred = selected.predict(X_test)
    labels = np.arange(len(class_names))
    cm = confusion_matrix(y_test, test_pred, labels=labels)
    print("\nFINAL HELD-OUT TEST RESULTS")
    print("Confusion matrix (rows=true class, columns=predicted class):")
    print(cm)
    print("Per-class scores:")
    print(classification_report(
        y_test, test_pred, labels=labels, target_names=class_names,
        zero_division=0, digits=3
    ))
    print(f"Final test macro F1: {f1_score(y_test, test_pred, average='macro'):.3f}")

    # Explain one actual mistake from an off-diagonal cell.
    mistakes = np.argwhere(cm > 0)
    mistake = next(((r, c, cm[r, c]) for r, c in mistakes if r != c), None)
    print("\nONE CLASS ERROR")
    if mistake:
        actual_idx, predicted_idx, count = mistake
        print(
            f"{count} test example(s) from actual class '{class_names[actual_idx]}' "
            f"were predicted as '{class_names[predicted_idx]}'. "
            "This is an observed class confusion, not a claim about its cause."
        )
    else:
        print("No off-diagonal error occurred in this test split.")

    print("\nSEPARATE REGRESSION METRICS (small numeric example from walkthrough)")
    true = np.array([12., 18., 24., 30.])
    estimate = np.array([10., 20., 22., 34.])
    mse = mean_squared_error(true, estimate)
    print("Actual:", true.tolist())
    print("Predicted:", estimate.tolist())
    print(f"MAE: {mean_absolute_error(true, estimate):.3f}")
    print(f"MSE: {mse:.3f}")
    print(f"RMSE: {np.sqrt(mse):.3f}")
    print(f"R2: {r2_score(true, estimate):.4f}")

if __name__ == "__main__":
    main()
