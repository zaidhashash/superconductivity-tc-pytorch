# Superconductivity Critical Temperature Prediction (PyTorch)

Predicting the critical temperature ($T_c$, in Kelvin) of superconducting materials from 81 physical and chemical features using a Deep Neural Network built with PyTorch.

## Dataset & Preprocessing
- **Source:** Superconductivity Data Set (`train.csv`, 21,263 rows, 81 features).
- **Cleaning:** Removed 66 exact duplicate rows prior to splitting, resulting in **21,197 unique samples**.
- **Splitting:** Stratified-free random split into **70% Train (14,837) / 15% Validation (3,180) / 15% Test (3,180)** (`random_state=42`).
- **Scaling:** `StandardScaler` fit strictly on the training set and applied to validation and test sets to prevent data leakage.

## Model Architecture & Training
- **Baseline:** Single-layer `LinearRegressionBaseline` (`nn.Linear`).
- **Deep Network (`DeepNetwork`):** 4-hidden-layer MLP `[256, 256, 128, 128]` with `ReLU` activations and He (Kaiming) normal initialization.
- **Optimization:** `Adam` (`lr=0.0015`), `MSELoss`, `batch_size=64`, trained for `150` epochs (`seed=42`).

## Results

| Model | Train MSE | Validation MSE | Test MSE | Test RMSE |
| :--- | :---: | :---: | :---: | :---: |
| Linear Regression Baseline | 345.23 | 353.88 | â€” | â€” |
| Deep Network (`[256, 256, 128, 128]`) | 57.41 | 112.43 | **109.86** | **10.48 K** |

The Deep Neural Network reduces validation error by ~68% compared to the linear baseline.

[https://github.com/zaidhashash/superconductivity-tc-pytorch/blob/main/assets/loss.png?raw=true]

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook superconductivity-tc-code.ipynb
```

## Future Work
- Address the gap between training MSE (`57.41`) and validation MSE (`112.43`) using regularization techniques such as `Dropout`, `Weight Decay` (L2), or `Early Stopping`.
