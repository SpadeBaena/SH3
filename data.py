import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from datetime import timedelta

# === 1. Cargar el archivo con las piezas ===
file_path = "FRENCOS TODO SEP.xlsx"
df = pd.read_excel(file_path)

# === 2. Preprocesamiento ===
# Columnas necesarias de cada Pieza de Frenco
df = df[["MachineID", "DTStamp", "GaugePass"]]

# Convertir fecha
df["DTStamp"] = pd.to_datetime(df["DTStamp"], errors="coerce")
df = df.dropna(subset=["GaugePass", "DTStamp"])

# Ordenar los datos por máquina y fecha
df = df.sort_values(["MachineID", "DTStamp"])

# === 3. Crear la variable objetivo: predecir si habrá una falla (GaugePass=0) dentro de 60 días ===
def future_fail(group):
    group["FutureFail"] = group["GaugePass"].shift(-1)
    group["DaysDiff"] = group["DTStamp"].shift(-1) - group["DTStamp"]
    group["FutureFail"] = np.where(
        (group["FutureFail"] == 0) & (group["DaysDiff"] <= timedelta(days=60)),
        1, 0
    )
    return group

df = df.groupby("MachineID", group_keys=False).apply(future_fail).reset_index(drop=True)
df = df.dropna(subset=["FutureFail"])

## === 4. Preparar variables para predicción real ===
df["DTStamp"] = pd.to_datetime(df["DTStamp"], errors="coerce")
df = df.dropna(subset=["GaugePass", "DTStamp"])

# Convertir fecha a número (días desde la primera medición)
df["DaysSinceStart"] = (df["DTStamp"] - df["DTStamp"].min()).dt.days

# Variables de entrada
X = df[["MachineID", "DaysSinceStart"]]
y = df["GaugePass"]

# === 5. Entrenamiento del modelo ===
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# === 6. Evaluación ===
y_pred = model.predict(X_test)
print("=== MATRIZ DE CONFUSIÓN ===")
print(confusion_matrix(y_test, y_pred))
print("\n=== REPORTE DE CLASIFICACIÓN ===")
print(classification_report(y_test, y_pred))

# === 7. Predicción de los próximos 60 días ===
future_days = pd.DataFrame({
    "DaysSinceStart": range(df["DaysSinceStart"].max()+1, df["DaysSinceStart"].max()+61)
})

predictions = []
for mid in df["MachineID"].unique():
    future = future_days.copy()
    future["MachineID"] = mid
    future["PrediccionGaugePass"] = model.predict(future[["MachineID", "DaysSinceStart"]])
    future["FechaPredicha"] = df["DTStamp"].max() + pd.to_timedelta(future["DaysSinceStart"] - df["DaysSinceStart"].max(), unit="D")
    future["FrencoLoop"] = f"Frenco Loop {mid}"
    predictions.append(future)

pred_df = pd.concat(predictions)
pred_df.to_excel("Prediccion_Futuro_Frencos.xlsx", index=False)
print("Predicciones futuras guardadas en 'Prediccion_Futuro_Frencos.xlsx'")

# === 8. Guardar resultados ===
df["Prediccion"] = model.predict(df[["MachineID", "DaysSinceStart"]])
df.to_excel("Predicciones_Frencos_Simplificado.xlsx", index=False)
print("Archivo generado: Predicciones_Frencos_Simplificado.xlsx")

# === 9. Gráfica de tendencia histórica y proyección futura ===
import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))

# Datos históricos (reales)
for mid, data in df.groupby("MachineID"):
    plt.plot(data["DTStamp"], data["GaugePass"], label=f"Histórico Loop {mid}", linewidth=2)
    fails = data[data["GaugePass"] == 0]
    plt.scatter(fails["DTStamp"], fails["GaugePass"], color="red", s=10, alpha=0.5)

# Datos futuros (predicciones)
for mid, data in pred_df.groupby("MachineID"):
    future_dates = data["FechaPredicha"]
    plt.plot(future_dates, data["PrediccionGaugePass"], "--", label=f"Predicción Loop {mid}")

plt.title("Tendencia y Predicción de GaugePass por Máquina")
plt.xlabel("Fecha")
plt.ylabel("GaugePass (1=OK, 0=Falla)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# === 10. Gráfica de conteo histórico de GaugePass por MachineID ===
plt.figure(figsize=(6,4))
df.groupby("MachineID")["GaugePass"].value_counts().unstack().plot(
    kind="bar", stacked=True, color=["red", "green"], figsize=(8,5)
)
plt.title("Piezas Aprobadas (1) y Rechazadas (0) por Máquina")
plt.xlabel("MachineID (Frenco Loop)")
plt.ylabel("Cantidad de piezas")
plt.legend(["Rechazadas (0)", "Aprobadas (1)"])
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()