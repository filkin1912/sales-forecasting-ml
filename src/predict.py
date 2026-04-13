import torch
from models.model import SalesNN
from src.utils import apply_normalization

model = SalesNN(num_features=3)
model.load_state_dict(torch.load("models/sales_model.pth"))
model.eval()

stats = torch.load("models/mean_std.pth")
mean, std = stats["mean"], stats["std"]

x = torch.tensor([[40.0, 20.0, 3]], dtype=torch.float32)
x_norm = apply_normalization(x, mean, std)

prediction = model(x_norm)
print("Predicted sales:", prediction.item())
