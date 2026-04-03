import numpy as np
import pandas as pd
import torch

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

# Display settings
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", "{:.4f}".format)
sns.set_theme(style="whitegrid")
%matplotlib inline

#Reproducibility
seed = 42
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
  torch.cuda.manual_seed(seed)

housing = fetch_california_housing(as_frame=True)

df = housing.frame  # includes both features and target
print(f"Dataset shape: {df.shape}")
print(f"\nFeature names: {housing.feature_names}")
print(f"Target name  : {housing.target_names}")

#Preview rows
df.head(10)

#preview tail
df.tail(5)

#data types & missing values
df.info()
# Check for missing values
missing = df.isnull().sum()
print("Missing values per column:")
print(missing[missing > 0] if missing.any() else "✅ No missing values found.")

#descriptive stats
df.describe().T

#TARGET VARIABLE = MedHouseVal
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# Histogram
axes[0].hist(df["MedHouseVal"], bins=50, color="steelblue", edgecolor="white")
axes[0].set_title("Distribution of Median House Value")
axes[0].set_xlabel("MedHouseVal ($100k)")
axes[0].set_ylabel("Frequency")

# Boxplot
axes[1].boxplot(df["MedHouseVal"], vert=True, patch_artist=True,
                boxprops=dict(facecolor="steelblue", color="navy"))
axes[1].set_title("Boxplot of Median House Value")
axes[1].set_ylabel("MedHouseVal ($100k)")

plt.tight_layout()
plt.show()


#Feature Distribution
features = housing.feature_names

df[features].hist(bins=40, figsize=(16, 10), color="cornflowerblue", edgecolor="white", layout=(2, 4))
plt.suptitle("Feature Distributions", fontsize=16, y=1.01)
plt.tight_layout()
plt.show()

#Pearson's Correlation Matrix
corr_matrix = df.corr(numeric_only=True)

plt.figure(figsize=(10, 8))
sns.heatmap(
    corr_matrix,
    annot=True, fmt=".2f",
    cmap="coolwarm", center=0,
    linewidths=0.5, square=True,
    cbar_kws={"shrink": 0.8}
)
plt.title("Feature Correlation Matrix", fontsize=14)
plt.tight_layout()
plt.show()

# Correlations with target only
print("Correlations with MedHouseVal (sorted):")
corr_matrix["MedHouseVal"].drop("MedHouseVal").sort_values(ascending=False)


#Further analysis of MedIncome to MedHouseVal
plt.figure(figsize=(8, 5))
plt.scatter(df["MedInc"], df["MedHouseVal"], alpha=0.1, s=5, color="steelblue")
plt.xlabel("Median Income (x $10,000)")
plt.ylabel("Median House Value ($100k)")
plt.title("Median Income vs. House Value")
plt.tight_layout()
plt.show()

#Further analysis of GeoLocation to MedHouseVal
plt.figure(figsize=(8, 10))
scatter = plt.scatter(
    df["Longitude"], df["Latitude"],
    c=df["MedHouseVal"], cmap="plasma",
    alpha=0.4, s=5
)
plt.colorbar(scatter, label="MedHouseVal ($100k)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("California Housing Prices by Location")
plt.tight_layout()
plt.show()

# Pairplot of important features
key_features = ["MedInc", "HouseAge", "AveRooms", "AveOccup", "MedHouseVal"]
sample_df = df[key_features].sample(2000, random_state=42)  # sample for speed

sns.pairplot(sample_df, plot_kws={"alpha": 0.3, "s": 10}, diag_kind="kde")
plt.suptitle("Pairplot of Key Features", y=1.02, fontsize=14)
plt.show()

#PREPROCESSIN
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Separate features and target
X_california = df.drop('MedHouseVal', axis=1).values   
y_california = df['MedHouseVal'].values                

# Train/test split (80% train, 20% test)
X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
    X_california, y_california, test_size=0.2, random_state=42
)

# Scale features (fit ONLY on training data)
scaler_b = StandardScaler()
X_train_b = scaler_b.fit_transform(X_train_b)
X_test_b  = scaler_b.transform(X_test_b)       # apply same transform, don't refit

print(f"Training samples : {X_train_b.shape[0]}")
print(f"Test samples     : {X_test_b.shape[0]}")
print(f"Features         : {X_train_b.shape[1]}")
print(f"\nAfter scaling — Training feature mean (should be ~0): {X_train_b.mean(axis=0).round(2)[:5]}")

#CUSTOM DATASET
class RegressionDataset(Dataset):
    """
    A generic Dataset for regression tasks.
    Accepts numpy arrays X (features) and y (continuous targets).
    """
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)  # shape: (N, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# Create dataset objects
train_dataset_b = RegressionDataset(X_train_b, y_train_b)
test_dataset_b  = RegressionDataset(X_test_b,  y_test_b)

# Wrap in DataLoaders
train_loader_b = DataLoader(train_dataset_b, batch_size=64, shuffle=True)
test_loader_b  = DataLoader(test_dataset_b,  batch_size=64, shuffle=False)

print(f"Train batches: {len(train_loader_b)}")
print(f"Test batches : {len(test_loader_b)}")

# Inspect one batch
for bX, by in train_loader_b:
    print(f"\nBatch X shape: {bX.shape}")   # (32, 8)
    print(f"Batch y shape: {by.shape}")     # (32, 1)
    break


#ARCHITECTURE

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model_california = nn.Sequential(
    nn.Linear(8, 64),    # 18 input features → 64 hidden neurons
    nn.ReLU(),
    nn.Linear(64, 36),
    nn.ReLU(),
    nn.Linear(36, 1)      # 36 → 1 output (the predicted house price)
    # No Sigmoid! We want an unbounded real number.
).to(device)

print(model_california)
print(f"\nTotal trainable parameters: {sum(p.numel() for p in model_california.parameters()):,}")


import time # 1. Import the time module
criterion_california = nn.L1Loss()
optimizer_california = torch.optim.RMSprop(model_california.parameters(), lr=0.001) # 

num_epochs = 100
train_losses_b, val_losses_b = [], []

# --- START TIMER ---
start_time = time.time() 
for epoch in range(num_epochs):
    # ── Train ──────────────────────────────────────────────
    model_california.train()
    epoch_train_loss = 0.0
    for bX, by in train_loader_b:
        bX, by = bX.to(device), by.to(device)
        preds = model_california(bX)
        loss  = criterion_california(preds, by)
        optimizer_california.zero_grad()
        loss.backward()
        optimizer_california.step()
        epoch_train_loss += loss.item()

    # ── Validate ───────────────────────────────────────────
    model_california.eval()
    epoch_val_loss = 0.0
    with torch.no_grad():
        for bX, by in test_loader_b:
            bX, by = bX.to(device), by.to(device)
            preds = model_california(bX)
            epoch_val_loss += criterion_california(preds, by).item()

    
    train_losses_b.append(epoch_train_loss / len(train_loader_b))
    val_losses_b.append(epoch_val_loss    / len(test_loader_b))

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1:>3}/{num_epochs}] | Train MAE: {train_losses_b[-1]:.2f} | Val MAE: {val_losses_b[-1]:.2f}")

# --- END TIMER ---
end_time = time.time()
total_duration = end_time - start_time

print(f"\n" + "-"*30)
print(f"Total Training Time: {total_duration:.2f} seconds")
print(f"Average Time per Epoch: {(total_duration/num_epochs):.4f} seconds")
print("-"*30)


#EVALUATION
model_california.eval()
all_preds, all_actuals = [], []

with torch.no_grad():
    for bX, by in test_loader_b:
        bX = bX.to(device)
        preds = model_california(bX).cpu().numpy()
        all_preds.extend(preds.flatten())
        all_actuals.extend(by.numpy().flatten())

all_preds   = np.array(all_preds)
all_actuals = np.array(all_actuals)

mae  = np.mean(np.abs(all_preds - all_actuals))
rmse = np.sqrt(np.mean((all_preds - all_actuals) ** 2))

print(f"Test MAE  : {mae:.2f}  (predictions off by ~${mae*100_000:.0f} on average)")
print(f"Test RMSE : {rmse:.2f}")

# Predicted vs Actual scatter
plt.figure(figsize=(7, 6))
plt.scatter(all_actuals, all_preds, alpha=0.6, color='steelblue', edgecolors='white', s=50)
plt.plot([0, 50], [0, 50], 'r--', label='Perfect prediction')
plt.xlabel("Actual MedHouseVal ($100K)")
plt.ylabel("Predicted MedHouseVal ($100K)")
plt.title(f"California Housing — Predicted vs Actual (MAE = {mae:.2f})")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 4))
plt.plot(train_losses_b, label='Train MSE', color='steelblue')
plt.plot(val_losses_b,   label='Val MAE',   color='tomato', linestyle='--')
plt.title("California Housing — MAE Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("MAE Loss")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
