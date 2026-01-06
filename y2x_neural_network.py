import numpy as np


x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 6, 8, 10], dtype=float)


w = 1.5
b = 0.0

learning_rate = 0.01
epochs = 100


for epoch in range(epochs):

    # Compute the predicted values using the current weights and bias
    y_hat = w * x + b

    # Calculate the Mean Squared Error loss
    loss = np.mean((y - y_hat) ** 2)

    # Compute the gradients of the loss with respect to weights and bias
    # Gradients (derived by hand)
    dL_dyhat = -2 * (y - y_hat)

    dw = np.mean(dL_dyhat * x)
    db = np.mean(dL_dyhat)

    # Update the weights and bias using gradient descent
    w -= learning_rate * dw
    b -= learning_rate * db

    # Print progress
    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | w: {w:.4f} | b: {b:.4f}")


print("\nFinal parameters:")
print(f"w ≈ {w:.4f}")
print(f"b ≈ {b:.4f}")


def predict(x):
    return (w*x) + b


print(f"Predict 10={predict(100)}")
