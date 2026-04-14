import pandas as pd
import torch
from torch import nn
from models.model import SalesModel
from src.utils import normalize

df = pd.read_csv("data/sales.csv")

# Use ALL 4 columns as input features
X = torch.tensor(df[["visitors", "temperature", "weekday", "sales"]].values, dtype=torch.float32)

# Target is still sales
y = torch.tensor(df[["sales"]].values, dtype=torch.float32)

# Normalize all 4 input features
X_norm, mean, std = normalize(X)

torch.save({"mean": mean, "std": std}, "models/mean_std.pth")

model = SalesModel(num_features=4)
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(2000):
    pred = model(X_norm)
    loss = loss_fn(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

torch.save(model.state_dict(), "models/sales_model.pth")

print("Training complete. Model saved.")
