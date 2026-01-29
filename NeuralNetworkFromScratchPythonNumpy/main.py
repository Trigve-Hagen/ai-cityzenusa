import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import os
import struct

def load_mnist_data(set_type='train'):
    # Define the relative path components
    data_dir = 'mnist_data'

    # Construct the absolute path
    # os.path.abspath('.') gets the absolute path of the current directory
    current_dir = os.path.abspath(os.getcwd())

    # Define file names based on set_type
    if set_type == 'train':
        labels_path = os.path.join(current_dir, data_dir, 'train-labels.idx1-ubyte')
        images_path = os.path.join(current_dir, data_dir, 'train-images.idx3-ubyte')
    else:
        labels_path = os.path.join(current_dir, data_dir, 't10k-labels.idx1-ubyte')
        images_path = os.path.join(current_dir, data_dir, 't10k-images.idx3-ubyte')

    # Read labels
    with open(labels_path, 'rb') as lbpath:
        magic, n = struct.unpack('>II', lbpath.read(8))
        labels = np.fromfile(lbpath, dtype=np.uint8)

    # Read images
    with open(images_path, 'rb') as imgpath:
        magic, num, rows, cols = struct.unpack(">IIII", imgpath.read(16))
        images = np.fromfile(imgpath, dtype=np.uint8).reshape(len(labels), 784)

    return images, labels

# Load data
train_img, train_lbl = load_mnist_data(set_type='train')
test_img, test_lbl = load_mnist_data(set_type='test')

# Create the final dictionary structure
mnist_dataset = {
    "training_images": train_img,
    "training_labels": train_lbl,
    "test_images": test_img,
    "test_labels": test_lbl
}

x_train, y_train, x_test, y_test = (
    mnist_dataset["training_images"],
    mnist_dataset["training_labels"],
    mnist_dataset["test_images"],
    mnist_dataset["test_labels"],
)

print(
    "The shape of training images: {} and training labels: {}".format(
        x_train.shape, y_train.shape
    )
)
print(
    "The shape of test images: {} and test labels: {}".format(
        x_test.shape, y_test.shape
    )
)

# Take the 60,000th image (indexed at 59,999) from the training set,
# reshape from (784, ) to (28, 28) to have a valid shape for displaying purposes.
mnist_image = x_train[59999, :].reshape(28, 28)
# Set the color mapping to grayscale to have a black background.
# plt.imshow(mnist_image, cmap="gray")
# Display the image.
# plt.show()

# Display 5 random images from the training set.
num_examples = 5
seed = 147197952744
rng = np.random.default_rng(seed)

fig, axes = plt.subplots(1, num_examples)
for sample, ax in zip(rng.choice(x_train, size=num_examples, replace=False), axes):
    ax.imshow(sample.reshape(28, 28), cmap="gray")

# print("The data type of training images: {}".format(x_train.dtype))
# print("The data type of test images: {}".format(x_test.dtype))

# Normalize the arrays by dividing them by 255 (and thus promoting the data type
# from uint8 to float64) and then assign the train and test image data variables
# — x_train and x_test — to training_images and train_labels, respectively.
# To reduce the model training and evaluation time in this example, only a
# subset of the training and test images will be used. Both training_images
# and test_images will contain only 1,000 samples each out of the complete
# datasets of 60,000 and 10,000 images, respectively. These values can be
# controlled by changing the training_sample and test_sample below, up to their
# maximum values of 60,000 and 10,000.
training_sample, test_sample = 1000, 1000
training_images = x_train[0:training_sample] / 255
test_images = x_test[0:test_sample] / 255

# print("The data type of training images: {}".format(training_images.dtype))
# print("The data type of test images: {}".format(test_images.dtype))

# One Hot Encoding
# Networks are designed with the number of outputs node equal to the number of
# classes you want to determine.
# The iris dataset has three output possibilities.

# example:
# 0: 'Iris-setosa'
# 1: 'Iris-versicolor'
# 2: 'Iris-virginica'

# One Hot Encoding:
# [1, 0, 0] - Iris-setosa
# [0, 1, 0] - Iris-versicolor
# [0, 0, 1] - Iris-virginica

# If the flower is for example Iris-virginica

# Output Neuron 0 -- 0.001
# Output Neuron 1 -- 0.005
# Output Neuron 2 -- 0.994

# Argmax then further adjusts the output to this

# Output Neuron 0 -- 0
# Output Neuron 1 -- 0
# Output Neuron 2 -- 1

# The numbers set has 10 possibilities.
def one_hot_encoding(labels, dimension=10):
    # Define a one-hot variable for an all-zero vector
    # with 10 dimensions (number labels from 0 to 9).
    one_hot_labels = labels[..., None] == np.arange(dimension)[None]
    # Return one-hot encoded labels.
    return one_hot_labels.astype(np.float64)

training_labels = one_hot_encoding(y_train[:training_sample])
test_labels = one_hot_encoding(y_test[:test_sample])

# print("The data type of training labels: {}".format(training_labels.dtype))
# print("The data type of test labels: {}".format(test_labels.dtype))

# print(training_labels[0])
# print(training_labels[1])
# print(training_labels[2])

# print(y_train[0])
# print(y_train[1])
# print(y_train[2])

# Start by creating a new random number generator, providing a seed for
# reproducibility:
seed = 884736743
rng = np.random.default_rng(seed)

# Define ReLU that returns the input if it's positive and 0 otherwise.
def relu(x):
    return (x >= 0) * x

# Set up a derivative of the ReLU function that returns 1 for a positive input
# and 0 otherwise.
def relu2deriv(output):
    return output >= 0

# Learning rate: learning_rate — helps limit the magnitude of weight updates to
# prevent them from overcorrecting.

# Epochs (iterations): epochs — the number of complete passes — forward and
# backward propagations — of the data through the network. This parameter can
# positively or negatively affect the results. The higher the iterations, the
# longer the learning process may take. Because this is a computationally
# intensive task, we have chosen a very low number of epochs (20). To get
# meaningful results, you should choose a much larger number.

# Size of the hidden (middle) layer in a network: hidden_size — different sizes
# of the hidden layer can affect the results during training and testing.

# Size of the input: pixels_per_image — you have established that the image
# input is 784 (28x28) (in pixels).

# Number of labels: num_labels — indicates the output number for the output
# layer where the predictions occur for 10 (0 to 9) handwritten digit labels.
learning_rate = 0.005
epochs = 20
hidden_size = 100
pixels_per_image = 784
num_labels = 10

weights_1 = 0.2 * rng.random((pixels_per_image, hidden_size)) - 0.1
weights_2 = 0.2 * rng.random((hidden_size, num_labels)) - 0.1

# To store training and test set losses and accurate predictions
# for visualization.
store_training_loss = []
store_training_accurate_pred = []
store_test_loss = []
store_test_accurate_pred = []

# This is a training loop.
# Run the learning experiment for a defined number of epochs (iterations).
for j in range(epochs):

    #################
    # Training step #
    #################

    # Set the initial loss/error and the number of accurate predictions to zero.
    training_loss = 0.0
    training_accurate_predictions = 0

    # For all images in the training set, perform a forward pass
    # and backpropagation and adjust the weights accordingly.
    for i in range(len(training_images)):
        # Forward propagation/forward pass:
        # 1. The input layer:
        #    Initialize the training image data as inputs.
        layer_0 = training_images[i]
        # 2. The hidden layer:
        #    Take in the training image data into the middle layer by
        #    matrix-multiplying it by randomly initialized weights.
        layer_1 = np.dot(layer_0, weights_1)
        # 3. Pass the hidden layer's output through the ReLU activation function.
        layer_1 = relu(layer_1)
        # 4. Define the dropout function for regularization.
        # This function cuts out neurons to like separating training and test
        # sets to reduce number of items a network trains on so it will guess
        # better on the test set.
        dropout_mask = rng.integers(low=0, high=2, size=layer_1.shape)
        # 5. Apply dropout to the hidden layer's output.
        layer_1 *= dropout_mask * 2
        # 6. The output layer:
        #    Ingest the output of the middle layer into the the final layer
        #    by matrix-multiplying it by randomly initialized weights.
        #    Produce a 10-dimension vector with 10 scores.
        layer_2 = np.dot(layer_1, weights_2)

        # Backpropagation/backward pass:
        # 1. Measure the training error (loss function) between the actual
        #    image labels (the truth) and the prediction by the model.
        training_loss += np.sum((training_labels[i] - layer_2) ** 2)
        # 2. Increment the accurate prediction count.
        training_accurate_predictions += int(
            np.argmax(layer_2) == np.argmax(training_labels[i])
        )
        # 3. Differentiate the loss function/error.
        layer_2_delta = training_labels[i] - layer_2
        # 4. Propagate the gradients of the loss function back through the hidden layer.
        layer_1_delta = np.dot(weights_2, layer_2_delta) * relu2deriv(layer_1)
        # 5. Apply the dropout to the gradients.
        layer_1_delta *= dropout_mask
        # 6. Update the weights for the middle and input layers
        #    by multiplying them by the learning rate and the gradients.
        weights_1 += learning_rate * np.outer(layer_0, layer_1_delta)
        weights_2 += learning_rate * np.outer(layer_1, layer_2_delta)

    # Store training set losses and accurate predictions.
    store_training_loss.append(training_loss)
    store_training_accurate_pred.append(training_accurate_predictions)

    ###################
    # Evaluation step #
    ###################

    # Evaluate model performance on the test set at each epoch.

    # Unlike the training step, the weights are not modified for each image
    # (or batch). Therefore the model can be applied to the test images in a
    # vectorized manner, eliminating the need to loop over each image
    # individually:

    results = relu(test_images @ weights_1) @ weights_2

    # Measure the error between the actual label (truth) and prediction values.
    test_loss = np.sum((test_labels - results) ** 2)

    # Measure prediction accuracy on test set
    test_accurate_predictions = np.sum(
        np.argmax(results, axis=1) == np.argmax(test_labels, axis=1)
    )

    # Store test set losses and accurate predictions.
    store_test_loss.append(test_loss)
    store_test_accurate_pred.append(test_accurate_predictions)

    # Summarize error and accuracy metrics at each epoch
    print(
        (
            f"Epoch: {j}\n"
            f"  Training set error: {training_loss / len(training_images):.3f}\n"
            f"  Training set accuracy: {training_accurate_predictions / len(training_images)}\n"
            f"  Test set error: {test_loss / len(test_images):.3f}\n"
            f"  Test set accuracy: {test_accurate_predictions / len(test_images)}"
        )
    )

    epoch_range = np.arange(epochs) + 1  # Starting from 1

# The training set metrics.
training_metrics = {
    "accuracy": np.asarray(store_training_accurate_pred) / len(training_images),
    "error": np.asarray(store_training_loss) / len(training_images),
}

# The test set metrics.
test_metrics = {
    "accuracy": np.asarray(store_test_accurate_pred) / len(test_images),
    "error": np.asarray(store_test_loss) / len(test_images),
}

# Display the plots.
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 5))
for ax, metrics, title in zip(
    axes, (training_metrics, test_metrics), ("Training set", "Test set")
):
    # Plot the metrics
    for metric, values in metrics.items():
        ax.plot(epoch_range, values, label=metric.capitalize())
    ax.set_title(title)
    ax.set_xlabel("Epochs")
    ax.legend()
plt.show()
