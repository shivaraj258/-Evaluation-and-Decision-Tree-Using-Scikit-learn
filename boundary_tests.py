"""Small boundary/regression checks for Week 04."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
import numpy as np

def main():
    # A single training example is a valid edge case for a tree.
    one = DecisionTreeClassifier(random_state=42).fit([[1.0, 2.0]], [0])
    assert one.predict([[1.0, 2.0]]).tolist() == [0]

    # Duplicate rows should be accepted.
    X = [[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]
    y = [0, 0, 1, 1]
    model = DecisionTreeClassifier(random_state=42).fit(X, y)
    assert model.predict(X).tolist() == y

    # Zero and negative numeric inputs are valid numeric features.
    model2 = DecisionTreeClassifier(random_state=42).fit(
        [[0.0], [-2.0], [2.0]], [0, 0, 1]
    )
    assert len(model2.predict([[0.0], [-2.0]])) == 2

    # Empty input is rejected clearly by scikit-learn.
    try:
        DecisionTreeClassifier().fit(np.empty((0, 1)), [])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for empty training input")

    print("PASS: single example")
    print("PASS: duplicate rows")
    print("PASS: zero and negative feature values")
    print("PASS: empty training input rejected with ValueError")
    print("PASS: all boundary checks")

if __name__ == "__main__":
    main()
