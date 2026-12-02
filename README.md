# Volatilidad a 5 días del QQQ con redes neuronales

Predicción de la volatilidad realizada anualizada de los próximos 5 días hábiles.

## Datos
Histórico diario del QQQ de Nasdaq (nasdaq.com), nov 2016 a nov 2026: `HistoricalData_1795464243627.csv`.

## Ejecución
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace volatilidad_qqq.ipynb
```
En Colab: subir el notebook y el CSV, correr `!pip install arch` y ejecutar todo.
Tarda unos minutos en CPU.

## Resultados en prueba (2024 en adelante)
| Modelo | QLIKE | RMSE | MAE |
|---|---|---|---|
| LSTM log (final) | 0.358 | 0.091 | 0.063 |
| LSTM base | 0.387 | 0.088 | 0.058 |
| GARCH(1,1) | 0.403 | 0.099 | 0.066 |
| HAR-RV | 0.410 | 0.100 | 0.070 |

Tablas y figuras completas en `resultados/`. Semillas fijas (0 a 4); puede haber diferencias pequeñas entre versiones.
