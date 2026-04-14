from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import pandas as pd
import torch

from models.model import SalesModel

app = FastAPI()

templates = Jinja2Templates(directory="templates")

model_path = "models/sales_model.pth"
norm_path = "models/mean_std.pth"

model = SalesModel(num_features=4)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

mean_std = torch.load(norm_path, map_location="cpu")
mean = mean_std["mean"]
std = mean_std["std"]


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "upload.html",
        {"request": request, "predictions": None}
    )


@app.post("/upload-csv", response_class=HTMLResponse)
async def upload_csv(request: Request, file: UploadFile = File(...)):
    df = pd.read_csv(file.file)

    df = df[["visitors", "temperature", "weekday", "sales"]]

    X = torch.tensor(df.values, dtype=torch.float32)
    X_norm = (X - mean) / std

    with torch.no_grad():
        preds = model(X_norm).squeeze().tolist()

    if isinstance(preds, float):
        preds = [preds]

    return templates.TemplateResponse(
        "upload.html",
        {"request": request, "predictions": preds}
    )
