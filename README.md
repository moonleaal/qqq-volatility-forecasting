# Volatilidad a 5 días del QQQ con redes neuronales

El modelo recibe 60 días hábiles (11 variables por día) y predice la volatilidad
anualizada de los siguientes 5 días hábiles.

## Instalación (Python 3.12 o superior)
```bash
git clone https://github.com/moonleaal/qqq-volatility-forecasting
cd qqq-volatility-forecasting
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Demostración
```bash
python demo.py 
python demo.py --fecha 2025-04-02   # ejemplo donde el modelo falla
```

## Reproducir el resultado principal
```bash
python entrenar_v1.py
```
(LSTM: QLIKE 0.358, RMSE 0.091, MAE 0.063; HAR-RV: QLIKE 0.410).

## Experimentos completos
```bash
jupyter nbconvert --to notebook --execute --inplace volatilidad_qqq.ipynb
```

## Datos
Histórico diario del QQQ de Nasdaq (nasdaq.com), nov 2016 a nov 2026.
Semillas fijas (0 a 4); puede haber diferencias pequeñas entre equipos.
