from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint
import joblib
import pickle

def build_model():
  # Load Dataset
  data = load_iris()
  X, y = data.data, data.target

  # Split Data into Train and Test Sets
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

  # Model Training
  model = RandomForestClassifier()
  model.fit(X_train, y_train)

  # Model Evaluation
  y_pred = model.predict(X_test)
  accuracy = accuracy_score(y_test, y_pred)

  print(f"Accuracy: {accuracy:.2f}")
  return model, X_train, X_test, y_train, y_test, X, y


def cross_validate(model, X, y):
  # Cross-Validation with K=5
  scores = cross_val_score(model, X, y, cv=5)

  print(f"Cross-Validation Scores: {scores}")
  print(f"Mean Score: {scores.mean():.2f}")


def plot_training():
  # Sample Data
  np.random.seed(42)
  X = np.random.rand(100, 1) * 10
  y = 2 * X.squeeze() + 1 + np.random.randn(100) * 2

  # Polynomial Regression with Different Degrees
  train_errors, test_errors = [], []
  degrees = range(1, 10)

  for degree in degrees:
      model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
      model.fit(X, y)

      y_train_pred = model.predict(X)
      train_errors.append(mean_squared_error(y, y_train_pred))

      # Simulate test data
      X_test = np.random.rand(50, 1) * 10
      y_test = 2 * X_test.squeeze() + 1 + np.random.randn(50) * 2
      y_test_pred = model.predict(X_test)
      test_errors.append(mean_squared_error(y_test, y_test_pred))

  # Plot Training and Test Errors
  plt.plot(degrees, train_errors, label='Training Error')
  plt.plot(degrees, test_errors, label='Test Error')
  plt.xlabel('Model Complexity (Degree)')
  plt.ylabel('Mean Squared Error')
  plt.legend()
  plt.show()


def grid_search_cross_validate(X_train, y_train):
  # Parameter Grid
  param_grid = {
      'n_estimators': [50, 100, 200],
      'max_depth': [None, 10, 20],
      'min_samples_split': [2, 5, 10]
  }

  # Grid Search with Cross-Validation
  grid_search = GridSearchCV(RandomForestClassifier(), param_grid, cv=5)
  grid_search.fit(X_train, y_train)

  print(f"Best Parameters: {grid_search.best_params_}")
  print(f"Best Cross-Validation Score: {grid_search.best_score_:.2f}")


def randomized_search_cross_validate(X_train, y_train):
  # Parameter Distributions
  param_dist = {
      'n_estimators': randint(50, 200),
      'max_depth': [None, 10, 20, 30],
      'min_samples_split': randint(2, 11)
  }

  # Randomized Search with Cross-Validation
  random_search = RandomizedSearchCV(RandomForestClassifier(), param_distributions=param_dist, n_iter=10, cv=5, random_state=42)
  random_search.fit(X_train, y_train)

  print(f"Best Parameters: {random_search.best_params_}")
  print(f"Best Cross-Validation Score: {random_search.best_score_:.2f}")


def save_model(model, X_test, y_test):
  # Save the model
  joblib.dump(model, 'random_forest_model.joblib')

  # Load the model
  loaded_model = joblib.load('random_forest_model.joblib')

  print(y_test)
  print(loaded_model.predict(X_test))

  # print(f"Loaded Model Accuracy: {accuracy_score(y_test, loaded_model.predict(X_test)):.2f}")

def load_model(model, X_test, y_test):
  # Save the model
  with open('random_forest_model.pkl', 'wb') as file:
      pickle.dump(model, file)

  # Load the model
  with open('random_forest_model.pkl', 'rb') as file:
      loaded_model = pickle.load(file)

  print(y_test)
  print(loaded_model.predict(X_test))
  # print(f"Loaded Model Accuracy: {accuracy_score(y_test, loaded_model.predict(X_test)):.2f}")



model, X_train, X_test, y_train, y_test, X, y = build_model()
cross_validate(model, X, y)
plot_training()
grid_search_cross_validate(X_train, y_train)
randomized_search_cross_validate(X_train, y_train)
save_model(model, X_test, y_test)
load_model(model, X_test, y_test)
