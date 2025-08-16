from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# Dataset: [Density, Electromagnetic Wave] and Metal Type
X = np.array([
    [7.8, 15.2],   # Iron
    [8.9, 13.5],   # Copper
    [2.7, 20.1],   # Aluminum
    [7.9, 15.0],   # Iron
    [8.8, 13.7],   # Copper
    [2.8, 20.0],   # Aluminum
    [7.7, 15.3],   # Iron
    [8.95, 13.6],  # Copper
    [2.65, 20.2]   # Aluminum
])

y = np.array([
    'Iron', 'Copper', 'Aluminum',
    'Iron', 'Copper', 'Aluminum',
    'Iron', 'Copper', 'Aluminum'
])

# Splitting the dataset into training and testing sets to evaluate model performance.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Using the well-known and popular K-Nearest Neighbors (KNN) method for classification.
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Making predictions on the test set.
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Testing with a new sample.
sample = np.array([[8.85, 13.8]])
print("Prediction for sample:", model.predict(sample)[0])

# This is the first prototype and is currently under research and development