from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import pandas as pd

templates = Jinja2Templates(directory="templates")

app = FastAPI(title="LSTM Close Price Forecast")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request,
        "upload.html",
        {"result": None},
    )


@app.post("/generate-forecast", response_class=HTMLResponse)
async def generate_forecast(request: Request, file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")

    try:
        from src.lstm_price import forecast_close_price

        df = pd.read_csv(file.file, skipinitialspace=True)
        result = forecast_close_price(df)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process CSV: {exc}") from exc

    return templates.TemplateResponse(
        request,
        "upload.html",
        {"result": result},
    )
