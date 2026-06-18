import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from datetime import date, timedelta

print("PyTorch ready:", torch.__version__)

FEATURE_COLUMNS = [
    "open", "high", "low", "close", "volume",
    "rsi", "macd", "custom_signal",
    "news_sent", "news_count",
    "social_sent", "social_vol",
    "inflation", "interest", "gdp",
]

# ---------------------------------------------------------
# 1) Generate 120-day CSV (human-readable) the file data_120_days.csv is already created
# ---------------------------------------------------------
# np.random.seed(42)

# days = 120
# rows = []
# start_date = date(2024, 1, 1)
# price = 100.0

# for i in range(days):
#     open_p = round(price + np.random.uniform(-1, 1), 2)
#     high_p = round(open_p + np.random.uniform(0, 2), 2)
#     low_p = round(open_p - np.random.uniform(0, 2), 2)
#     close_p = round(low_p + (high_p - low_p) * np.random.rand(), 2)
#     volume = int(np.random.randint(800_000, 2_000_000))

#     rsi = round(np.random.uniform(40, 70), 2)
#     macd = round(np.random.uniform(-1, 1), 3)
#     custom_signal = round(np.random.uniform(0, 1), 3)

#     news_sent = round(np.random.uniform(-1, 1), 3)
#     news_count = int(np.random.randint(0, 20))

#     social_sent = round(np.random.uniform(-1, 1), 3)
#     social_vol = int(np.random.randint(100, 2000))

#     inflation = 3.2
#     interest = 4.5
#     gdp = 1.8

#     rows.append({
#         "date": (start_date + timedelta(days=i)).isoformat(),
#         "open": open_p,
#         "high": high_p,
#         "low": low_p,
#         "close": close_p,
#         "volume": volume,
#         "rsi": rsi,
#         "macd": macd,
#         "custom_signal": custom_signal,
#         "news_sent": news_sent,
#         "news_count": news_count,
#         "social_sent": social_sent,
#         "social_vol": social_vol,
#         "inflation": inflation,
#         "interest": interest,
#         "gdp": gdp,
#     })

#     price = close_p

# df = pd.DataFrame(rows)
# df.to_csv("data_120_days.csv", index=False, float_format="%.3f")
# print("CSV file created: data_120_days.csv")

# ---------------------------------------------------------
# 2) Load CSV → X_all (numeric features only)
# Vector = ordered list of numbers. Here each row/day is one vector (15 features).
# ---------------------------------------------------------
df = pd.read_csv("data_120_days.csv", skipinitialspace=True)
df.columns = df.columns.str.strip() #removes whitespace from column names
X_all = torch.tensor(df[FEATURE_COLUMNS].values, dtype=torch.float32) #converts pandas DataFrame to PyTorch tensor

# ---------------------------------------------------------
# 3) Нормализация (min-max)
# ---------------------------------------------------------
## Нормализираме всеки feature поотделно (Min‑Max) → скалираме всички колони 
# в диапазон 0–1, LSTM модел работи по-добре с нормализирани данни

X_min = X_all.min(dim=0).values 
X_max = X_all.max(dim=0).values
X_norm = (X_all - X_min) / (X_max - X_min + 1e-8)

# Export normalized data (same table layout as data_120_days.csv)
def export_table_csv(path, frame):
    cols = list(frame.columns)
    sep = ",  "
    display = {}
    for col in cols:
        if col == "date":
            display[col] = [str(v) for v in frame[col]]
        else:
            display[col] = [f"{float(v):.6f}" for v in frame[col]]
    widths = {
        col: max(len(col), max(len(v) for v in display[col]))
        for col in cols
    }

    def center(text, width):
        text = str(text)
        if len(text) >= width:
            return text
        pad = width - len(text)
        left = pad // 2
        return " " * left + text + " " * (pad - left)

    lines = [sep.join(center(col, widths[col]) for col in cols)]
    for i in range(len(frame)):
        lines.append(sep.join(display[col][i].rjust(widths[col]) for col in cols))
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

norm_df = pd.DataFrame(X_norm.numpy(), columns=FEATURE_COLUMNS) #converts PyTorch tensor to pandas DataFrame
norm_df.insert(0, "date", df["date"].values)
export_table_csv("X_norm_datafile.csv", norm_df) 
# print("X_norm exported: X_norm_datafile.csv")

# ---------------------------------------------------------
# 4) Target = close price (нормализиран)
# ---------------------------------------------------------
CLOSE_INDEX = 3 #column close price index 
y_all = X_norm[:, CLOSE_INDEX] #target column (close price)/constant column

# ---------------------------------------------------------
# 5) Създаваме последователности/sequences (sliding window)
# ---------------------------------------------------------
sequence_length = 10   # 10 дни вход → следващ ден

def create_sequences(X, y, seq_len):
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_len):
        X_seq.append(X[i:i+seq_len])
        y_seq.append(y[i+seq_len])
    return torch.stack(X_seq), torch.stack(y_seq)

X_seq, y_seq = create_sequences(X_norm, y_all, sequence_length)

print("X_seq shape:", X_seq.shape) #(110, 10, 15) → 
                                   # (110 sequences, sequence length=10 days, 15 features)
print("y_seq shape:", y_seq.shape) # (110,) — one target 'close price' per sequence

# ---------------------------------------------------------
# 6) LSTM модел - Long Short‑Term Memory
# LSTM learns patterns from the last 10 days and predicts the next day’s close price.
# Input: 10 days × 15 features, all normalized 0–1
# Reads day 1 → day 2 → … → day 10 and remembers useful patterns (trends, changes)
# Output: one predicted close price(day 11, or day 121 at the end)
# LSTM е като мозък, който помни предишните стъпки, докато обработва следващите.
# Обикновената невронна мрежа вижда само текущия ред.
# LSTM вижда контекст, докато обработва следващите. (по-добра памет за повече от 1 ред)
# hidden_size = колко „неврони“ има вътре в LSTM паметта. 
# За малки данни → 16 или 32 е идеално.За големи данни → 64–256.

# ---------------------------------------------------------
class PriceLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=32): #input_size = брой features всеки ден ( 15 features) 
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True) #batch_first=True → (sequences, days, features) → 
#                               15           32                   (110, 10, 15) → (batch size, sequence length, input size)
                                                                               #размер на батча/пакета → 110 sequences
        self.fc = nn.Linear(hidden_size, 1) #финален линеен слой, който: 
        # взима последното LSTM състояние и го превръща 
        # в едно число → прогнозата за цената

    def forward(self, x): 
        out, _ = self.lstm(x) # 1) LSTM reads 10 days
        out = out[:, -1, :]   # 2) keep only last day’s summary
        return self.fc(out)   # 3) turn it into one predicted price

model = PriceLSTM(input_size=X_seq.shape[2]) # input_size = колко features има всеки ден ( 15 features) 
                                             # (110 sequences, sequence length=10 days, 15 features)
criterion = nn.MSELoss() #Mean Squared Error loss function/measures how wrong the prediction is
optimizer = torch.optim.Adam(model.parameters(), lr=0.01) #Adam built-in algorithm that learns 
                                                         # from the loss and updates the model.

# ---------------------------------------------------------
# 7) Тренировка
# ---------------------------------------------------------
epochs = 200
for epoch in range(epochs):
    optimizer.zero_grad()
    preds = model(X_seq).squeeze() #calls PriceLSTM.forward(X_seq) → returns tensor 
    # of shape (110, 10, 15) → (110, 1) → (110)close price guesses for 110 sequences
    #preds = f(weights, X_seq)
    loss = criterion(preds, y_seq) #compares predictions(preds)vs real values(y_seq) → loss
    # Gradient = for each weight, how much and in which direction to change it so loss goes down.
    loss.backward() #runs backpropagation and calculates gradients for all parameters(weights) 
                    # in the model.
    optimizer.step() #via Adam algorithm updates the model parameters(weights) based 
                     #on the gradients.

    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")

# ---------------------------------------------------------
# 8) Прогноза за ден 121
# ---------------------------------------------------------
X_last = X_norm[-sequence_length:].unsqueeze(0) #takes last '10 days * 15 features' of normalized 
#data and adds a dimension(batch dimension) also removes one dimension

model.eval() #sets the model to evaluation mode → disables dropout and batch normalization, 
#torch.no_grad() is used to disable gradient calculation during inference to save memory and time.
with torch.no_grad(): #disables gradient calculation → faster inference
    pred_norm = model(X_last).item() #calls PriceLSTM.forward(X_last) → returns 
                                     #tensor of shape (1,) → (1, 1) → (1)removes one dimension

# Денормализираме обратно към реална цена
close_min = X_min[CLOSE_INDEX] #gets the minimum value of the close price column
close_max = X_max[CLOSE_INDEX] #gets the maximum value of the close price column
pred_real = pred_norm * (close_max - close_min) + close_min #denormalizes the predicted price

print(f"\nPredicted close price for day 121: {pred_real:.4f}")
