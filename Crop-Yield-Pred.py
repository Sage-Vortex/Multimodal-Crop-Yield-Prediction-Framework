import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import numpy as np

# Step 1: Load Dataset
df = pd.read_csv(r"C:\Users\rajwa\Desktop\DataSets\OSRes\indiancrop_dataset.csv")
X = df.drop("CROP_PRICE", axis=1)
y = df["CROP_PRICE"]

for col in ["STATE", "CROP"]:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

# Dataset class
class CropDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(CropDataset(X_train, y_train), batch_size=32, shuffle=True)
test_loader = DataLoader(CropDataset(X_test, y_test), batch_size=32, shuffle=False)

# Attention Module
class Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, dim)  # keep same dimension
        )

    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        return x * weights  # element-wise multiply, keep same dim


# ResNet Block with attention
class ResNetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, x):
        return x + self.fc(x)  # keep same dimension

class ResNetRegressor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.block1 = ResNetBlock(128)
        self.block2 = ResNetBlock(128)
        self.attn = Attention(128)  # attention at the end
        self.fc_out = nn.Linear(128, 1)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(self.block1(x))
        x = self.dropout(self.block2(x))
        x = self.attn(x)  # returns shape (batch_size, 128)
        return self.fc_out(x)


# Transformer with temporal attention
class TransformerRegressor(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2):
        super().__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, 1)  # output 1 value for regression

    def forward(self, x):
        # x shape: (batch_size, input_dim)
        x = self.embedding(x)  # (batch_size, d_model)
        x = self.transformer(x.unsqueeze(1))  # add sequence dim: (batch_size, seq_len=1, d_model)
        x = x.mean(dim=1)  # pool across seq_len
        return self.fc_out(x)  # (batch_size, 1)

# Hybrid with cross-modal fusion
class HybridModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.resnet = ResNetRegressor(input_dim)
        self.transformer = TransformerRegressor(input_dim)
        self.fc_out = nn.Linear(2, 1)
    def forward(self, x):
        res_out = self.resnet(x)
        trans_out = self.transformer(x)
        combined = torch.cat([res_out, trans_out], dim=1)  # cross-modal fusion
        return self.fc_out(combined)

# Training Function
def train_model(model, train_loader, test_loader, epochs=30):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    history = {"val_mse": [], "val_mae": [], "val_r2": []}
    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                y_pred = model(X_batch)
                val_preds.append(y_pred)
                val_true.append(y_batch)
        val_preds = torch.cat(val_preds).numpy()
        val_true = torch.cat(val_true).numpy()
        mse = ((val_preds - val_true)**2).mean()
        mae = mean_absolute_error(val_true, val_preds)
        r2 = r2_score(val_true, val_preds)
        history["val_mse"].append(mse)
        history["val_mae"].append(mae)
        history["val_r2"].append(r2)
        print(f"Epoch {epoch+1}/{epochs}: MSE={mse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")
    return history

# Run models
input_dim = X_train.shape[1]
resnet_model = ResNetRegressor(input_dim)
transformer_model = TransformerRegressor(input_dim)
hybrid_model = HybridModel(input_dim)

print("\nTraining ResNet...")
resnet_hist = train_model(resnet_model, train_loader, test_loader)
print("\nTraining Transformer...")
transformer_hist = train_model(transformer_model, train_loader, test_loader)
print("\nTraining Hybrid Model...")
hybrid_hist = train_model(hybrid_model, train_loader, test_loader)

# Plot Comparison
plt.figure(figsize=(12, 6))
epochs = range(1, len(resnet_hist["val_mse"])+1)
plt.plot(epochs, resnet_hist["val_mse"], label="ResNet MSE")
plt.plot(epochs, transformer_hist["val_mse"], label="Transformer MSE")
plt.plot(epochs, hybrid_hist["val_mse"], label="Hybrid MSE")
plt.xlabel("Epochs")
plt.ylabel("Validation MSE")
plt.title("Validation MSE Comparison")
plt.legend()
plt.grid(True)
plt.show()

# Uncertainty Estimation (MC Dropout)
def mc_dropout_prediction(model, X, T=50):
    model.train()  # keep dropout active
    preds = []
    with torch.no_grad():
        for _ in range(T):
            preds.append(model(X).numpy())
    preds = np.array(preds)
    mean = preds.mean(axis=0)
    std = preds.std(axis=0)
    return mean, std

mean_preds, std_preds = mc_dropout_prediction(hybrid_model, X_test)
plt.figure(figsize=(10,5))
plt.errorbar(range(len(mean_preds)), mean_preds.flatten(), yerr=std_preds.flatten(), fmt='o', alpha=0.5)
plt.title("Hybrid Model Predictions with Uncertainty")
plt.xlabel("Sample Index")
plt.ylabel("Predicted Crop Price")
plt.show()
