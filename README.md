# Profits for Restaurant Franchise Prediction (Linear Regression from Scratch)

An end-to-end implementation of **Simple Linear Regression** built from scratch in Python to predict a target value ($y$) from a numerical input feature ($x$), structured around predicting restaurant franchise profits.

## Overview

This notebook walks through data preparation, exploratory visualization, manual cost and gradient computation, batch gradient descent optimization, model evaluation, visualization, and inference on unseen inputs without relying on high-level ML modeling wrappers.

## Key Features & Workflow

* **Data Loading, Cleaning & Splitting (`prepare_train_test`)**
  * Reads input datasets (such as `data1.txt` or `.csv`) and extracts feature and target columns by index or column name.
  * Coerces values to numeric, drops missing/invalid entries (`NaN`), shuffles with a fixed seed (`random_state=42`), and splits the dataset into **94 training** and **24 test** samples (`test_size=0.2`).
  * Applies feature standardization (`(x - mean) / std`) computed strictly from the training set to prevent data leakage, saving `x_mean` and `x_std` for later inference.
* **Data Distribution Visualization**
  * Plots a scatter plot comparing training and test data distributions prior to training.
* **Cost Function & Gradient Descent (`compute_cost`, `compute_gradient`, `gradient_descent`)**
  * Implements the squared-error cost function and partial derivatives with respect to weight (`w`) and bias (`b`).
  * Runs batch gradient descent for **1,500 iterations** with learning rate `alpha = 0.01`, converging to a cost of **`20.40`** with learned parameters **`w = 5.5679`** and **`b = 8.1121`**.
* **Model Evaluation (`evaluate_model`)**
  * Computes **MAE**, **RMSE**, and **$R^2$** on both training and test splits:
    * **Train:** `MAE = 4.6464`, `RMSE = 6.3874`, `R² = 0.4318`
    * **Test:** `MAE = 4.6319`, `RMSE = 6.9687`, `R² = 0.1440`
* **Regression Line & New Predictions (`predict_new`)**
  * Plots the fitted linear regression line over the training and test points.
  * Predicts outputs for new inputs after scaling them with the saved training mean and standard deviation (e.g., `3.5 -> 4.31` and `7.0 -> 6.46`).

## Tech Stack

* **Python** (`NumPy`, `Pandas`, `Matplotlib`)
* **Jupyter Notebook**

## Project Structure

* `Profits for restaurant franchise prediction.ipynb` — Main notebook containing the full pipeline and executed outputs.
* `data1.txt` — Input dataset referenced by default in the notebook.
