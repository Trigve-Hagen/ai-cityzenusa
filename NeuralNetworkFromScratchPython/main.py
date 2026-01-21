import numpy as np

# Define the network structure
input_size = 2  # Number of input neurons
hidden_size = 2  # Number of hidden neurons
output_size = 1  # Number of output neurons

# Initialize weights and biases
def initialize_parameters(input_size, hidden_size, output_size):
  np.random.seed(1)  # For reproducibility
  weights = {
    'W1': np.random.randn(hidden_size, input_size) * 0.01,
    'b1': np.zeros((hidden_size, 1)),
    'W2': np.random.randn(hidden_size, input_size) * 0.01,
    'b2': np.zeros((output_size, 1)),
  }
  return weights

# Sigmoid activation function
def sigmoid(z):
  return 1 / (1 + np.exp(-z))

# ReLU activation function
def relu(z):
  return np.maximum(0, z)

def forward_propagation(X, weights):
  # Extract weights and biases
  W1, b1 = weights['W1'], weights['b1']
  W2, b2 = weights['W2'], weights['b2']

  # Forward pass
  Z1 = np.dot(W1, X) + b1
  A1 = relu(Z1)
  Z2 = np.dot(W2, A1) + b2
  A2 = sigmoid(Z2)

  # Store values for backpropagation
  cache = (Z1, A1, W1, b1, Z2, A2, W2, b2)
  return A2, cache

def compute_loss(Y, A2):
  m = Y.shape[1]  # Number of examples
  loss = -1/m * np.sum(Y * np.log(A2) + (1 - Y) * np.log(1 - A2))
  return loss

def backward_propagation(X, Y, cache):
  # Extract values from cache
  (Z1, A1, W1, b1, Z2, A2, W2, b2) = cache
  m = X.shape[1]

  # Backward pass
  dZ2 = A2 - Y
  dW2 = 1/m * np.dot(dZ2, A1.T)
  db2 = 1/m * np.sum(dZ2, axis = 1, keepdims = True)

  dA1 = np.dot(W2.T, dZ2)
  dZ1 = dA1 * (A1 > 0)  # Derivative of ReLU
  dW1 = 1/m * np.dot(dZ1, X.T)
  db1 = 1/m * np.sum(dZ1, axis = 1, keepdims = True)

  # Store gradients
  gradients = {
    'dW1': dW1,
    'db1': db1,
    'dW2': dW2,
    'db2': db2
  }
  return gradients

def update_parameters(weights, gradients, learning_rate):
  # Update weights and biases
  weights['W1'] = np.array(weights['W1']) - np.array(learning_rate * gradients['dW1'])
  weights['b1'] = np.array(weights['b1']) - np.array(learning_rate * gradients['db1'])
  weights['W2'] = np.array(weights['W2']) - np.array(learning_rate * gradients['dW2'])
  weights['b2'] = np.array(weights['b2']) - np.array(learning_rate * gradients['db2'])
  return weights

def train(X, Y, input_size, hidden_size, output_size, epochs, learning_rate):
  #Initialize parameters
  weights = initialize_parameters(input_size, hidden_size, output_size)

  # Training loop
  for i in range(epochs):
    # Forward propagation
    A2, cache = forward_propagation(X, weights)

    # Compute loss
    loss = compute_loss(Y, A2)

    # Backward propagation
    gradients = backward_propagation(X, Y, cache)

    # Update parameters
    weights = update_parameters(weights, gradients, learning_rate)

    # Print loss every 100 epochs
    if i % 100 == 0:
      print(f"Epoch {i}, Loss {loss:.4f}")

  return weights

# Example usage
X = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])  # Input data (4 examples, 2 features)
Y = np.array([[0, 1, 1, 0]])  # XOR output labels

# Train the network
trained_weights = train(X, Y, input_size, hidden_size, output_size, epochs=1000, learning_rate=0.1)
