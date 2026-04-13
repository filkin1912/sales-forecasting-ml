# Sales Forecasting ML System

An end‑to‑end machine learning system for predicting sales using PyTorch.  
The project includes data preprocessing, feature normalization, neural network training, prediction scripts, and a FastAPI service for deployment.

This repository demonstrates a clean, production‑style project structure suitable for learning, prototyping, or extending into a real forecasting solution.

## Features

- Neural network model built with PyTorch
- Feature normalization (mean/std)
- Training pipeline (src/train.py)
- Prediction script (src/predict.py)
- FastAPI endpoint for real‑time predictions
- Clean and modular project structure
- Easy to extend with more features or better models

## Project Structure

```text
sales_forecasting_ml/
│
├── api/
│   └── api.py               # FastAPI service
│
├── data/
│   └── sales.csv            # Training data
│
├── models/
│   ├── model.py             # Neural network definition
│   ├── mean_std.pth         # Saved normalization stats
│   └── sales_model.pth      # Trained model weights
│
├── src/
│   ├── train.py             # Training script
│   ├── predict.py           # Prediction script
│   └── utils.py             # Normalization helpers
│
├── requirements.txt
└── README.md
```


## Installation

Clone the repository:

git clone https://github.com/filkin1912/sales-forecasting-ml.git <br>
cd sales-forecasting-ml

Create a virtual environment (optional but recommended):

python -m venv .venv
source .venv/bin/activate   # Linux/Mac
.venv\Scripts\activate      # Windows

Install dependencies:

**pip install -r requirements.**

## Training the Model

Make sure your dataset is inside data/sales.csv.

Then run:

**python -m src.train**

This will:
- load the CSV
- normalize the features
- train the neural network
- save the model to models/sales_model.pth
- save normalization stats to models/mean_std.pth

## Making Predictions

To run a prediction using the trained model:

**python -m src.predict**

You will see output like:

Predicted sales: ***

You can modify the input values inside predict.py.

## Running the API

Start the FastAPI server:

**uvicorn api.api:app --reload**

Open the interactive API docs:

http://localhost:8000/docs

You can now send requests like:

POST /predict?visitors=40&temperature=20&weekday=3

## Future Improvements

- Add more features (weather, holidays, promotions)
- Add train/validation split
- Add early stopping
- Use LSTM/GRU for time‑series forecasting
- Deploy with Docker
- Build a simple web UI
- Add logging and monitoring

## License

This project is open‑source and free to use for learning or development.
