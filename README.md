# California Housing Price Prediction

A deep learning project using PyTorch to predict median house values in California districts based on the 1990 census data.

## Overview

This project implements a complete machine learning pipeline:
1.  **Exploratory Data Analysis (EDA)**: Visualizing feature distributions, correlations, and geographic price variations.
2.  **Preprocessing**: Feature scaling using `StandardScaler` and dataset splitting.
3.  **Deep Learning Model**: A multi-layer perceptron (MLP) built with PyTorch.
4.  **Training & Evaluation**: Training with Mean Absolute Error (MAE) loss and evaluating performance with RMSE and visualization.

## Dataset

The **California Housing Dataset** contains 20,640 samples with 8 features:
- `MedInc`: Median income in block group.
- `HouseAge`: Median house age in block group.
- `AveRooms`: Average number of rooms per household.
- `AveBedrms`: Average number of bedrooms per household.
- `Population`: Block group population.
- `AveOccup`: Average number of household members.
- `Latitude`: Block group latitude.
- `Longitude`: Block group longitude.

**Target**: `MedHouseVal` (Median house value for California districts, expressed in hundreds of thousands of dollars).

## Model Architecture

The model is a feed-forward neural network:
- **Input Layer**: 8 features.
- **Hidden Layer 1**: 64 neurons with ReLU activation.
- **Hidden Layer 2**: 36 neurons with ReLU activation.
- **Output Layer**: 1 neuron (linear activation for regression).

## Requirements

To run the Python script, you need:
```bash
pip install numpy pandas torch matplotlib seaborn scikit-learn
```

## Results

- **Loss Function**: Mean Absolute Error (MAE).
- **Optimizer**: RMSprop.
- **Performance**: The model typically achieves a validation MAE that translates to predictions being off by approximately $50,000 - $70,000 on average (depending on training variance).

## Visualizations Included
- Feature Correlation Heatmap.
- Geographic Scatter Plot (Price by Location).
- Training Loss Curves.
- Predicted vs. Actual Scatter Plot.
