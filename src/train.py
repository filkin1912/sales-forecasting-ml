import pandas as pd
import torch
from torch import nn
from models.model import SalesNN
from src.utils import normalize

df = pd.read_csv("data/sales.csv")

X = torch.tensor(df[["visitors", "temperature", "weekday"]].values, dtype=torch.float32)
y = torch.tensor(df[["sales"]].values, dtype=torch.float32)

X_norm, mean, std = normalize(X)

torch.save({"mean": mean, "std": std}, "models/mean_std.pth")

model = SalesNN(num_features=3)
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
