import torch
from fastapi import FastAPI
from models.model import SalesNN
from utils import apply_normalization

app = FastAPI()

model = SalesNN(num_features=3)
model.load_state_dict(torch.load("models/sales_model.pth"))
model.eval()

stats = torch.load("models/mean_std.pth")
mean, std = stats["mean"], stats["std"]


@app.post("/predict")
def predict(visitors: float, temperature: float, weekday: int):
    x = torch.tensor([[visitors, temperature, weekday]], dtype=torch.float32)
    x_norm = apply_normalization(x, mean, std)
    y = model(x_norm)
    return {"predicted_sales": float(y.item())}
