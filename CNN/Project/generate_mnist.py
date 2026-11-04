"""
Helper script to generate mnist_train.csv and mnist_test.csv from keras.datasets.mnist.
Run this script if the CSV files are not present in CNN/Project/.
"""

import os
import pandas as pd
from tensorflow import keras

def generate_csvs():
    train_path = os.path.join(os.path.dirname(__file__), "mnist_train.csv")
    test_path = os.path.join(os.path.dirname(__file__), "mnist_test.csv")

    if os.path.exists(train_path) and os.path.exists(test_path):
        print("MNIST CSV files already exist.")
        return

    print("Downloading and preparing MNIST dataset...")
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    cols = [f"{r}x{c}" for r in range(1, 29) for c in range(1, 29)]

    if not os.path.exists(train_path):
        print("Saving mnist_train.csv (60,000 samples)...")
        df_train = pd.DataFrame(X_train.reshape(-1, 784), columns=cols)
        df_train.insert(0, "label", y_train)
        df_train.to_csv(train_path, index=False)
        print("mnist_train.csv created successfully.")

    if not os.path.exists(test_path):
        print("Saving mnist_test.csv (10,000 samples)...")
        df_test = pd.DataFrame(X_test.reshape(-1, 784), columns=cols)
        df_test.insert(0, "label", y_test)
        df_test.to_csv(test_path, index=False)
        print("mnist_test.csv created successfully.")

if __name__ == "__main__":
    generate_csvs()
