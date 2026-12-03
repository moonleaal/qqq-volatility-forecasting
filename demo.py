"""Demostración: una fecha de entrada y la volatilidad que predice el modelo.
Uso:  python demo.py                     (última fecha disponible)
      python demo.py --fecha 2025-04-02
"""
import argparse
import numpy as np
import pandas as pd
import torch
from modelo import *

ap = argparse.ArgumentParser()
ap.add_argument("--fecha", help="AAAA-MM-DD")
args = ap.parse_args()

data = cargar()
if args.fecha:
    hit = data.index[data.Date == args.fecha]
    if len(hit) == 0:
        raise SystemExit("Esa fecha no es un día hábil con datos.")
    i = int(hit[0])
else:
    i = len(data) - 1
if i < W - 1:
    raise SystemExit("Se necesitan 60 días previos.")

ck = torch.load("modelo_v1.pt", weights_only=True)
pred = predecir(data, ck, [i])[0]
row = data.iloc[i]
har = np.exp(np.r_[1, row[["HAR_1", "HAR_5", "HAR_22"]].values.astype(float)] @ np.array(ck["har_beta"])) * ck["har_smear"]

print(f"\nENTRADA: 60 días hábiles que terminan el {row.Date.date()} (11 variables por día)")
print("Últimos 5 días:")
print(data.iloc[i - 4:i + 1][["Date", "Close", "High", "Low", "Volume", "Log_Return"]].to_string(index=False))
print("\nSALIDA: volatilidad anualizada esperada para los siguientes 5 días hábiles")
print(f"  LSTM:   {pred:.1%}")
print(f"  HAR-RV: {har:.1%}")
if np.isnan(row.Target):
    print("  Observada: todavía no disponible")
else:
    print(f"  Observada: {row.Target:.1%}")
