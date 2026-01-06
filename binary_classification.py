import numpy as np


# INPUTS
x = np.array([1, -1, -3, 1, -1.4, 1.4, 2, -1], dtype=float)

# OUTPUTS
y = np.array([1, 0, 0, 1, 0, 1, 1, 0], dtype=float)

w = 0.2
b = 0.0

learning_rate = 0.1
epochs = 100


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


for epoch in range(epochs):

    # CALCULATE THE SUM OF INPUTS
    z = w * x + b

    #  VALUE AFTER THE ACTIVATION FUNCTION
    y_hat = sigmoid(z)

    epsilon = 1e-8  # to avoid log(0)
    loss = -np.mean(
        y * np.log(y_hat + epsilon) +
        (1 - y) * np.log(1 - y_hat + epsilon)
    )

    dz = y_hat - y
    dw = np.mean(dz * x)
    db = np.mean(dz)

    # ----- UPDATE -----
    w -= learning_rate * dw
    b -= learning_rate * db

    if epoch % 10 == 0:
        print(f"Epoch {epoch:4d} | Loss: {loss:.4f}")


def predict(x):
    return sigmoid(w * x + b)


test_x = np.array([-2, -0.5, 0.5, 2])
print(predict(test_x))
