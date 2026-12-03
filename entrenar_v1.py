"""Entrena el modelo final (5 semillas), guarda los pesos e imprime el resultado en prueba."""
import copy, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from modelo import *

torch.set_num_threads(2)
t0 = time.time()
data = cargar()
data = data.dropna(subset=["Target"]).reset_index(drop=True)
y = data.Target.values
pos = np.arange(len(data))
tr = pos[(data.Target_End <= "2021-12-31") & (pos >= W - 1)]
va = pos[(data.Date >= "2022-01-01") & (data.Target_End <= "2023-12-31")]
te = pos[data.Date >= "2024-01-01"]

A = data[COLS].values.astype(float)
x_mean, x_std = A[:tr[-1] + 1].mean(0), A[:tr[-1] + 1].std(0) + 1e-12
S = ventanas(data, x_mean, x_std)
t = np.log(y)
y_mean, y_std = t[tr].mean(), t[tr].std()
z = torch.tensor((t - y_mean) / y_std, dtype=torch.float32)

estados, smears = [], []
for seed in range(5):
    torch.manual_seed(seed)
    net = LSTM()
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.0)
    mse = nn.MSELoss()
    best, state, wait = np.inf, None, 0
    for epoch in range(100):
        net.train()
        for b in torch.randperm(len(tr), generator=gen).split(32):
            j = torch.as_tensor(tr)[b]
            opt.zero_grad()
            mse(net(S[j]), z[j]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = mse(net(S[va]), z[va]).item()
        if v < best:
            best, state, wait = v, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
        if wait >= 10:
            break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        lp = net(S).numpy() * y_std + y_mean
    estados.append(state)
    smears.append(float(np.sqrt(np.mean((y[tr] / np.exp(lp[tr]))**2))))
    print("semilla", seed, "lista")

# referencia HAR-RV
M = np.c_[np.ones(len(data)), data[["HAR_1", "HAR_5", "HAR_22"]].values]
tr_har = pos[data.Target_End <= "2021-12-31"]
beta = np.linalg.lstsq(M[tr_har], np.log(y[tr_har]), rcond=None)[0]
har_smear = float(np.sqrt(np.mean((y[tr_har] / np.exp(M[tr_har] @ beta))**2)))

ck = dict(estados=estados, smear=smears, x_mean=x_mean.tolist(), x_std=x_std.tolist(),
          y_mean=float(y_mean), y_std=float(y_std), har_beta=beta.tolist(), har_smear=har_smear)
torch.save(ck, "modelo_v1.pt")

def metricas(p):
    q = (y[te] / p)**2
    return (f"QLIKE {np.mean(q - np.log(q) - 1):.3f} | RMSE {np.sqrt(np.mean((y[te] - p)**2)):.3f} "
            f"| MAE {np.mean(np.abs(y[te] - p)):.3f}")

har = np.exp(M[te] @ beta) * har_smear
print("Prueba LSTM log:", metricas(predecir(data, ck, te)))
print("Prueba HAR-RV:  ", metricas(har))
print(f"Parametros: {sum(p.numel() for p in LSTM().parameters())} | tiempo: {time.time() - t0:.0f} s")
