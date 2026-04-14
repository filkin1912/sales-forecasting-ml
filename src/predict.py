import torch
from models.model import SalesModel
from src.utils import apply_normalization

model = SalesModel(num_features=4)
model.load_state_dict(torch.load("models/sales_model.pth"))
model.eval()

stats = torch.load("models/mean_std.pth")
mean, std = stats["mean"], stats["std"]

# Example input with 4 features
x = torch.tensor([[40.0, 20.0, 3.0, 300.0]], dtype=torch.float32)
x_norm = apply_normalization(x, mean, std)

prediction = model(x_norm)
print("Predicted sales:", prediction.item())
