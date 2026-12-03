"""Datos, variables y red del modelo final (V1). Mismo procedimiento que el notebook."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

CSV = "HistoricalData_1795464243627.csv"
H, W = 5, 60
RAW = ["Log_Return", "Absolute_Return", "Squared_Return", "Volume_Change", "Intraday_Range",
       "Opening_Gap", "Volatility_5D", "Volatility_21D", "Volatility_63D"]
COLS = ["Log_Return", "neg_ret", "HAR_1", "HAR_5", "HAR_22", "log_range",
        "abs_gap", "log_vol_chg", "log_v5", "log_v21", "log_v63"]


def cargar():
    df = pd.read_csv(CSV)
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df = df.sort_values("Date").reset_index(drop=True).rename(columns={"Close/Last": "Close"})
    r = np.log(df.Close / df.Close.shift(1))
    df["Log_Return"] = r
    df["Absolute_Return"] = r.abs()
    df["Squared_Return"] = r**2
    df["Volume_Change"] = df.Volume.pct_change()
    df["Intraday_Range"] = (df.High - df.Low) / df.Close
    df["Opening_Gap"] = df.Open / df.Close.shift(1) - 1
    for w in (5, 21, 63):
        df[f"Volatility_{w}D"] = r.rolling(w).std() * np.sqrt(252)
        df[f"log_v{w}"] = np.log(df[f"Volatility_{w}D"] + 0.01)
    for w in (1, 5, 22):
        df[f"HAR_{w}"] = np.log(np.sqrt((r**2).rolling(w).mean() * 252) + 0.01)
    df["log_range"] = np.log(df.Intraday_Range)
    df["abs_gap"] = df.Opening_Gap.abs()
    df["neg_ret"] = np.minimum(r, 0)
    df["log_vol_chg"] = np.log(df.Volume).diff()
    fut = pd.concat([r.shift(-i)**2 for i in range(1, H + 1)], axis=1)
    df["Target"] = np.sqrt(fut.sum(axis=1, min_count=H) / H) * np.sqrt(252)
    df["Target_End"] = df.Date.shift(-H)
    return df.dropna(subset=RAW + COLS).reset_index(drop=True)


class LSTM(nn.Module):
    def __init__(self, k=len(COLS)):
        super().__init__()
        self.lstm1 = nn.LSTM(k, 64, batch_first=True)
        self.dropout = nn.Dropout(0.20)
        self.lstm2 = nn.LSTM(64, 32, batch_first=True)
        self.fc1 = nn.Linear(32, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out, _ = self.lstm2(self.dropout(out))
        return self.fc2(self.relu(self.fc1(out[:, -1]))).squeeze(-1)


def ventanas(data, mean, std):
    A = (data[COLS].values.astype(float) - mean) / std
    S = np.zeros((len(data), W, len(COLS)), np.float32)
    for t in range(W - 1, len(data)):
        S[t] = A[t - W + 1:t + 1]
    return torch.tensor(S)


def predecir(data, ck, filas):
    S = ventanas(data, np.array(ck["x_mean"]), np.array(ck["x_std"]))[filas]
    preds = []
    for state, smear in zip(ck["estados"], ck["smear"]):
        net = LSTM()
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            lp = net(S).numpy() * ck["y_std"] + ck["y_mean"]
        preds.append(np.clip(np.exp(lp) * smear, 0.02, None))
    return np.mean(preds, axis=0)
