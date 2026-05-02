import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

np.set_printoptions(precision=4, suppress=True)

CLASS_NAMES = ["setosa", "versicolor", "virginica"]


def print_prediction_details(
    model: LogisticRegression,
    scaler: StandardScaler,
    raw_sample: np.ndarray,
    actual_label: int,
    sample_number: int,
) -> None:
    # Match the preprocessing used during training before making a prediction.
    scaled_sample = scaler.transform(raw_sample.reshape(1, -1))
    # Logistic Regression produces one raw score per class before probabilities.
    weighted_sums = model.decision_function(scaled_sample)[0]
    # Softmax converts the class scores into probabilities that sum to 1.
    probabilities = model.predict_proba(scaled_sample)[0]
    # The final prediction is the class with the highest probability.
    predicted_label = int(np.argmax(probabilities))
    predicted_score = float(weighted_sums[predicted_label])
    predicted_probability = float(probabilities[predicted_label])

    print(f"\nSample {sample_number}")
    print("Input feature values:", raw_sample)
    print(
        "Explanation: These are the original iris measurements "
        "[sepal length, sepal width, petal length, petal width]."
    )
    print("Scaled feature values:", scaled_sample[0])
    print(
        "Explanation: The features are standardized before prediction so each feature is on a similar scale."
    )
    print("Weighted sums (logit scores):", weighted_sums)
    print(
        "Explanation: Logistic Regression multiplies each scaled feature by a learned weight, adds a bias term, "
        "and produces one score for each class. A larger score means the model is leaning more strongly toward that class."
    )
    print("Class probabilities:", probabilities)
    print(
        "Explanation: The three scores are converted into probabilities with the softmax function. "
        "The probabilities add up to 1.0, and the largest probability becomes the prediction."
    )
    print(
        "Prediction method: Logistic Regression computes a weighted sum for each class, "
        "then converts the scores into probabilities using the softmax function."
    )
    print(
        f"Final decision: The class '{CLASS_NAMES[predicted_label]}' is chosen because it has "
        f"the highest score ({predicted_score:.4f}) and the highest probability ({predicted_probability:.4f})."
    )
    print("Predicted class:", CLASS_NAMES[predicted_label])
    print("Actual class:", CLASS_NAMES[actual_label])


def main() -> None:
    iris = load_iris()
    X = iris.data
    y = iris.target

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # Simple Logistic Regression setup with minimal tuning.
    model = LogisticRegression(random_state=42, max_iter=200)
    model.fit(X_train, y_train)

    test_accuracy = model.score(X_test, y_test)
    print("Logistic Regression on the Iris dataset")
    print(f"Test accuracy: {test_accuracy:.4f}")

    print("\n=== Sample Test Predictions ===")
    for index in range(3):
        print_prediction_details(
            model=model,
            scaler=scaler,
            raw_sample=X_test_raw[index],
            actual_label=int(y_test[index]),
            sample_number=index + 1,
        )


if __name__ == "__main__":
    main()
