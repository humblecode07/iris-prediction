import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler    

np.set_printoptions(precision=4, suppress=True)

CLASS_NAMES = ["setosa", "versicolor", "virginica"]


def one_hot_encode(labels: np.ndarray, num_classes: int) -> np.ndarray:
    encoded = np.zeros((labels.shape[0], num_classes))
    encoded[np.arange(labels.shape[0]), labels] = 1.0
    return encoded


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    epsilon = 1e-12
    clipped = np.clip(y_pred, epsilon, 1.0 - epsilon)
    return -np.sum(y_true * np.log(clipped)) / y_true.shape[0]


class SimpleANN:
    def __init__(self, input_size: int, hidden_size: int, output_size: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.5, size=(input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = rng.normal(0, 0.5, size=(hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))

    def forward(self, X: np.ndarray) -> dict[str, np.ndarray]:
        # First layer: combine inputs with weights and biases.
        z1 = X @ self.W1 + self.b1
        # Hidden neurons apply ReLU so only positive activations pass through.
        a1 = relu(z1)
        # Output layer combines hidden activations into one score per class.
        z2 = a1 @ self.W2 + self.b2
        # Softmax turns the output scores into class probabilities.
        a2 = softmax(z2)
        return {"X": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2}

    def backward(self, cache: dict[str, np.ndarray], y_true: np.ndarray) -> dict[str, np.ndarray]:
        batch_size = y_true.shape[0]
        dz2 = (cache["a2"] - y_true) / batch_size
        dW2 = cache["a1"].T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        dz1 = (dz2 @ self.W2.T) * relu_derivative(cache["z1"])
        dW1 = cache["X"].T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)
        return {"dz2": dz2, "dW2": dW2, "db2": db2, "dz1": dz1, "dW1": dW1, "db1": db1}

    def update(self, grads: dict[str, np.ndarray], learning_rate: float) -> None:
        self.W1 -= learning_rate * grads["dW1"]
        self.b1 -= learning_rate * grads["db1"]
        self.W2 -= learning_rate * grads["dW2"]
        self.b2 -= learning_rate * grads["db2"]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # Prediction probabilities come from the forward pass output.
        return self.forward(X)["a2"]

    def predict(self, X: np.ndarray) -> np.ndarray:
        # The predicted class is the output neuron with the highest probability.
        return np.argmax(self.predict_proba(X), axis=1)


def print_forward_pass(model: SimpleANN, sample: np.ndarray, actual_label: int) -> None:
    cache = model.forward(sample)
    print("\n=== Forward Propagation Example ===")
    print("Input values:", sample[0])
    print("Hidden layer weighted sums (z1):", cache["z1"][0])
    print("Hidden layer activations (a1):", cache["a1"][0])
    print("Output layer weighted sums (z2):", cache["z2"][0])
    print("Output probabilities (softmax):", cache["a2"][0])
    predicted_label = int(np.argmax(cache["a2"][0]))
    print("Predicted class:", CLASS_NAMES[predicted_label])
    print("Actual class:", CLASS_NAMES[actual_label])


def print_backprop_example(model: SimpleANN, sample: np.ndarray, target: np.ndarray, learning_rate: float) -> None:
    cache = model.forward(sample)
    grads = model.backward(cache, target)
    loss = cross_entropy(target, cache["a2"])

    print("\n=== Backpropagation Example ===")
    print("Training sample:", sample[0])
    print("Target one-hot vector:", target[0])
    print("Predicted probabilities:", cache["a2"][0])
    print("Cross-entropy loss:", loss)
    print("Output layer error (dz2):", grads["dz2"][0])
    print("Gradient dW2:\n", grads["dW2"])
    print("Gradient db2:", grads["db2"][0])
    print("Hidden layer error (dz1):", grads["dz1"][0])
    print("Gradient dW1:\n", grads["dW1"])
    print("Gradient db1:", grads["db1"][0])

    old_w2 = model.W2.copy()
    old_b2 = model.b2.copy()
    old_w1 = model.W1.copy()
    old_b1 = model.b1.copy()

    model.update(grads, learning_rate)

    print("\nWeight update using learning rate =", learning_rate)
    print("Old W2 (first row):", old_w2[0])
    print("New W2 (first row):", model.W2[0])
    print("Old b2:", old_b2[0])
    print("New b2:", model.b2[0])
    print("Old W1 (first row):", old_w1[0])
    print("New W1 (first row):", model.W1[0])
    print("Old b1:", old_b1[0])
    print("New b1:", model.b1[0])

    model.W2 = old_w2
    model.b2 = old_b2
    model.W1 = old_w1
    model.b1 = old_b1


def select_backprop_example(model: SimpleANN, X_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Pick the training sample with the highest loss so the update is easier to see.
    probabilities = model.predict_proba(X_train)
    losses = -np.sum(y_train * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1)
    hardest_index = int(np.argmax(losses))
    return X_train[hardest_index : hardest_index + 1], y_train[hardest_index : hardest_index + 1]


def train_model(model: SimpleANN, X_train: np.ndarray, y_train: np.ndarray, epochs: int, learning_rate: float) -> None:
    for epoch in range(epochs):
        cache = model.forward(X_train)
        grads = model.backward(cache, y_train)
        model.update(grads, learning_rate)

        if (epoch + 1) % 200 == 0 or epoch == 0:
            loss = cross_entropy(y_train, cache["a2"])
            accuracy = np.mean(np.argmax(cache["a2"], axis=1) == np.argmax(y_train, axis=1))
            print(f"Epoch {epoch + 1:4d} | loss={loss:.4f} | train_accuracy={accuracy:.4f}")


def print_test_predictions(model: SimpleANN, X_test: np.ndarray, y_test_labels: np.ndarray, raw_test: np.ndarray) -> None:
    probabilities = model.predict_proba(X_test)
    predictions = np.argmax(probabilities, axis=1)

    print("\n=== Sample Test Predictions ===")
    for index in range(3):
        print(f"\nSample {index + 1}")
        print("Original input values:", raw_test[index])
        print("Predicted probabilities:", probabilities[index])
        print("Predicted class:", CLASS_NAMES[predictions[index]])
        print("Actual class:", CLASS_NAMES[y_test_labels[index]])


def main() -> None:
    iris = load_iris()
    X = iris.data
    y_labels = iris.target
    y = one_hot_encode(y_labels, 3)

    X_train_raw, X_test_raw, y_train, y_test, y_train_labels, y_test_labels = train_test_split(
        X,
        y,
        y_labels,
        test_size=0.2,
        random_state=42,
        stratify=y_labels,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    model = SimpleANN(input_size=4, hidden_size=6, output_size=3, seed=42)
    learning_rate = 0.05

    print("Training ANN on the Iris dataset...")
    train_model(model, X_train, y_train, epochs=1000, learning_rate=learning_rate)

    test_predictions = model.predict(X_test)
    test_accuracy = np.mean(test_predictions == y_test_labels)
    print(f"\nTest accuracy: {test_accuracy:.4f}")

    print_forward_pass(model, X_test[0:1], y_test_labels[0])
    backprop_sample, backprop_target = select_backprop_example(model, X_train, y_train)
    print_backprop_example(model, backprop_sample, backprop_target, learning_rate)
    print_test_predictions(model, X_test, y_test_labels, X_test_raw)


if __name__ == "__main__":
    main()
