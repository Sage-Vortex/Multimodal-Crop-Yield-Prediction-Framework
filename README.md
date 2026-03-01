# Project Overview

This project implements a deep learning framework for **crop price prediction** using structured agricultural data. The objective is to evaluate how different neural architectures capture nonlinear relationships in tabular economic and environmental features affecting crop pricing. Rather than relying on a single modeling paradigm, the system compares three learning strategies: a residual neural network, a transformer-based regressor, and a hybrid architecture that fuses both representations.

The pipeline is designed as a complete experimental workflow integrating data preprocessing, feature encoding, neural model construction, training, evaluation, uncertainty estimation, and comparative visualization. The framework investigates whether combining residual learning with attention-based modeling improves regression accuracy and predictive reliability in agricultural price forecasting tasks.

---

# Data Preparation and Feature Engineering

The dataset is loaded from a CSV file containing agricultural attributes and corresponding crop prices. The target variable is:

* **CROP_PRICE** — continuous regression target representing market price.

Input features include categorical and numerical variables describing crop and regional characteristics.

## Preprocessing Steps

1. **Feature–Target Separation**

   * Input features (`X`) are separated from the target variable (`y`).

2. **Categorical Encoding**

   * Categorical columns (`STATE`, `CROP`) are converted into numerical representations using label encoding.

3. **Feature Normalization**

   * All features are standardized using `StandardScaler` to ensure zero mean and unit variance, improving neural network optimization stability.

4. **Train–Test Split**

   * Data is divided into training and testing subsets using an 80–20 split with a fixed random seed for reproducibility.

5. **Tensor Conversion**

   * Processed data is converted into PyTorch tensors for model training.

---

# Dataset and Data Loading

A custom PyTorch dataset class (`CropDataset`) encapsulates feature–label pairs and enables efficient batch processing through `DataLoader`.

Key characteristics:

* Batch size: 32
* Training data shuffled each epoch
* Test data evaluated without shuffling

This abstraction separates data handling from model logic, improving modularity.

---

# Modeling Architectures

The project evaluates three neural regression models representing different learning philosophies.

---

## Residual Neural Network (ResNet Regressor)

The ResNet-based model applies residual learning to tabular regression.

### Architecture Components

* Fully connected input projection layer
* Two residual blocks
* Dropout regularization
* Feature-wise attention module
* Linear regression output layer

### Residual Block

Each block learns a residual mapping:

```
output = x + F(x)
```

Residual connections stabilize gradient flow and allow deeper representations without degradation.

### Attention Mechanism

An attention module assigns learned weights across feature dimensions:

* Linear → Tanh → Linear transformation
* Softmax normalization
* Element-wise feature reweighting

This allows the model to emphasize influential feature interactions during prediction.

---

## Transformer Regressor

A transformer encoder is adapted for tabular regression.

### Design Strategy

* Input features projected into a latent embedding space.
* Transformer encoder layers model feature interactions using self-attention.
* Sequence dimension artificially introduced (length = 1).
* Mean pooling aggregates representations before regression output.

Although transformers are traditionally used for sequential data, this implementation explores their ability to model global feature relationships in structured datasets.

---

## Hybrid Model (Cross-Modal Fusion)

The hybrid architecture combines predictions from both models.

### Fusion Mechanism

1. Input data is processed independently by:

   * ResNet Regressor
   * Transformer Regressor
2. Outputs are concatenated.
3. A final linear layer learns optimal fusion weights.

This design assumes residual networks and transformers capture complementary statistical patterns.

---

# Training Procedure

All models share a unified training pipeline.

### Optimization

* Loss Function: Mean Squared Error (MSE)
* Optimizer: Adam
* Learning Rate: 0.001
* Epochs: 30

### Training Loop

Each epoch performs:

1. Forward propagation
2. Loss computation
3. Backpropagation
4. Parameter updates

Validation metrics are computed after every epoch.

---

# Evaluation Metrics

Model performance is evaluated using multiple regression metrics:

* **Mean Squared Error (MSE)** — penalizes large prediction errors.
* **Mean Absolute Error (MAE)** — interpretable average deviation.
* **R² Score** — proportion of variance explained.

Tracking multiple metrics provides a balanced evaluation of predictive accuracy and generalization.

---

# Comparative Visualization

Validation MSE across epochs is plotted for:

* ResNet model
* Transformer model
* Hybrid model

This visualization enables direct comparison of convergence behavior and stability during training.

---

# Uncertainty Estimation (Monte Carlo Dropout)

To quantify prediction uncertainty, the project applies **Monte Carlo Dropout**.

### Method

* Dropout remains active during inference.
* Multiple stochastic forward passes are performed.

The resulting error-bar visualization reflects confidence intervals for predicted crop prices.

This provides probabilistic insight beyond deterministic predictions.

---

# Experimental Outputs

The pipeline generates:

* Training logs with regression metrics
* Validation performance curves
* Model comparison plots
* Prediction uncertainty visualization

Together, these outputs support both quantitative evaluation and interpretability of model behavior.

---

# Contributions

* Residual neural network adapted for tabular agricultural regression
* Feature-wise attention mechanism for importance weighting
* Transformer encoder applied to structured non-sequential data
* Hybrid fusion of heterogeneous neural representations
* Unified training and evaluation framework
* Monte Carlo Dropout–based uncertainty estimation

---


---


# Summary

This project demonstrates how combining residual learning and attention-based transformer modeling can improve regression performance on agricultural tabular datasets. By integrating uncertainty estimation and comparative evaluation into a unified workflow, the framework moves beyond simple prediction toward interpretable and reliability-aware crop price forecasting.

---
