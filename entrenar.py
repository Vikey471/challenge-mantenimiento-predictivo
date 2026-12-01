# ==============================================================================
# CHALLENGE LAB: ENTRENAMIENTO DEL MODELO DE MANTENIMIENTO PREDICTIVO
# Clase: ISOF CLASS | Docente: Dra. Aiblis Susej Herrera Palafox
# ==============================================================================

import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ARCHIVO_CSV = "sensores_planta.csv"
ARCHIVO_MODELO = "modelo_mantenimiento.pkl"
FEATURES = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
OBJETIVO = "estado"

print(f"📂 1. Cargando dataset desde '{ARCHIVO_CSV}'...")

# 1. Leer el CSV (con corrección por si las filas quedaron entre comillas)
try:
    df = pd.read_csv(ARCHIVO_CSV, sep=",")
    if len(df.columns) == 1 and "," in df.columns[0]:
        col_unica = df.columns[0]
        nuevas_cols = [c.strip().strip('"').lower() for c in col_unica.split(",")]
        df = df[col_unica].astype(str).str.strip('"').str.split(",", expand=True)
        df.columns = nuevas_cols
    else:
        df.columns = df.columns.str.strip().str.lower()
    df = df.apply(pd.to_numeric, errors="coerce")
except FileNotFoundError:
    print(f"❌ Error: no se encontró '{ARCHIVO_CSV}'. Revisa que esté en la misma carpeta.")
    sys.exit(1)

print(f"✅ Registros leídos: {len(df)}")

# 2. Limpieza de nulos
df = df.dropna()
print(f"🧹 Registros después de dropna(): {len(df)}")

# 3. Validar columnas
faltantes = [c for c in FEATURES + [OBJETIVO] if c not in df.columns]
if faltantes:
    print(f"❌ Error: faltan las columnas {faltantes} en el CSV.")
    sys.exit(1)

X = df[FEATURES]
y = df[OBJETIVO].astype(int)
print(f"📊 Registros por estado: {y.value_counts().sort_index().to_dict()}")

# 4. División 80% / 20% (stratify mantiene los 3 estados en la prueba)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Entrenamiento
print("🧠 2. Entrenando RandomForestClassifier...")
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# 6. Evaluación
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")
if precision >= 0.80:
    print("✅ Cumple el requisito (>= 80%).")
else:
    print("⚠️ No alcanza el 80%. Revisa que los registros nuevos sean coherentes.")

# 7. Exportar
joblib.dump(modelo, ARCHIVO_MODELO)
print(f"💾 3. Modelo exportado como '{ARCHIVO_MODELO}'.")
