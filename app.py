# ==============================================================================
# CHALLENGE LAB: DASHBOARD DE MANTENIMIENTO PREDICTIVO + ÓRDENES DE TRABAJO (GROQ)
# Clase: ISOF CLASS | Docente: Dra. Aiblis Susej Herrera Palafox
# ==============================================================================

from datetime import datetime

import joblib
import pandas as pd
import streamlit as st
from groq import Groq

# --- 1. Configuración de la página ---
st.set_page_config(page_title="Mantenimiento Predictivo", page_icon="🏭", layout="wide")

ESTADOS = {
    0: "Operación Normal",
    1: "Mantenimiento Preventivo",
    2: "Fallo Crítico",
}

# --- 2. API Key protegida con st.secrets ---
try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    api_key = None  # Sin clave: la app sigue funcionando solo con el modelo de ML


# --- 3. Cargar el modelo (solo depende del .pkl, no del CSV) ---
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")


try:
    modelo = cargar_modelo()
except FileNotFoundError:
    st.error("❌ No se encontró 'modelo_mantenimiento.pkl'. Ejecuta primero: python entrenar.py")
    st.stop()


# --- 4. Detección dinámica de un modelo de chat activo en Groq ---
@st.cache_data(ttl=3600, show_spinner=False)
def detectar_modelo_groq(clave):
    client = Groq(api_key=clave)
    modelos_activos = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in
                   ["whisper", "guard", "tts", "playai", "embed", "orpheus", "allam", "compound"])
    ]
    if not modelos_activos:
        raise RuntimeError("No hay modelos de texto disponibles en la cuenta de Groq.")
    # Orden de preferencia: modelos grandes primero, luego cualquier chat disponible
    preferencias = ["llama-3.3-70b", "gpt-oss-120b", "llama", "gpt-oss", "kimi", "qwen", "gemma"]
    for pref in preferencias:
        for m in modelos_activos:
            if pref in m.lower():
                return m
    return modelos_activos[0]


# --- 5. Interfaz ---
st.title("🏭 Sistema Híbrido de Mantenimiento Predictivo")
st.write(
    "**Machine Learning (Random Forest)** clasifica el estado de la máquina y "
    "**Groq API** genera la Orden de Trabajo técnica."
)

st.sidebar.header("📡 Lecturas de Sensores")
temperatura = st.sidebar.slider("Temperatura (°C)", 40.0, 120.0, 60.0, step=0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", 0.0, 12.0, 1.5, step=0.1)
horas = st.sidebar.slider("Horas de operación", 0, 5000, 300, step=10)
presion = st.sidebar.slider("Presión (PSI)", 80.0, 160.0, 92.0, step=0.5)

st.subheader("📟 Lecturas actuales")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

# --- 6. Diagnóstico ---
if st.button("🔍 Diagnosticar Máquina", type="primary"):
    entrada = pd.DataFrame([{
        "temperatura_c": temperatura,
        "vibracion_mms": vibracion,
        "horas_operacion": horas,
        "presion_psi": presion,
    }])

    estado = int(modelo.predict(entrada)[0])
    probabilidades = modelo.predict_proba(entrada)[0]
    clases = [int(c) for c in modelo.classes_]
    prob_estado = probabilidades[clases.index(estado)] * 100

    st.subheader("📊 Diagnóstico del Modelo Predictivo")
    mensaje = f"**Estado {estado}: {ESTADOS[estado]}** (Probabilidad: {prob_estado:.1f}%)"
    if estado == 0:
        st.success(f"✅ {mensaje}")
    elif estado == 1:
        st.warning(f"⚠️ {mensaje}")
    else:
        st.error(f"🚨 {mensaje}")

    pcols = st.columns(len(clases))
    for i, c in enumerate(clases):
        pcols[i].metric(f"P({ESTADOS[c]})", f"{probabilidades[i] * 100:.1f}%")

    # --- 7. Orden de Trabajo con Groq (protegida con try/except) ---
    st.subheader("🤖 Dictamen / Orden de Trabajo (Groq API)")

    if not api_key:
        st.info("ℹ️ No hay GROQ_API_KEY configurada. Se muestra solo el diagnóstico de ML.")
    else:
        folio = f"OT-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        prompt_sistema = (
            "Eres un Jefe de Mantenimiento Industrial con 20 años de experiencia en plantas "
            "de manufactura automatizada. Respondes en español, de forma técnica, clara y concisa."
        )
        lecturas = (
            f"- Temperatura: {temperatura} °C\n"
            f"- Vibración: {vibracion} mm/s\n"
            f"- Horas de operación: {horas} hrs\n"
            f"- Presión: {presion} PSI\n"
            f"- Diagnóstico del modelo ML: Estado {estado} ({ESTADOS[estado]}), "
            f"probabilidad {prob_estado:.1f}%"
        )

        if estado == 0:
            prompt_usuario = (
                f"Un modelo de ML analizó una máquina con estas lecturas:\n{lecturas}\n\n"
                "Emite un DICTAMEN BREVE de monitoreo preventivo en Markdown (máximo 5 líneas): "
                "confirma que opera en rango normal e indica qué vigilar en la próxima inspección."
            )
        else:
            urgencia = "URGENTE - PARO INMEDIATO" if estado == 2 else "PREVENTIVA - PROGRAMADA"
            prompt_usuario = (
                f"Un modelo de ML analizó una máquina con estas lecturas:\n{lecturas}\n\n"
                f"Genera una ORDEN DE TRABAJO en Markdown con prioridad {urgencia}, "
                "con exactamente estas secciones:\n"
                f"1. **Folio:** {folio}\n"
                "2. **Diagnóstico:** qué lecturas están fuera de rango y la falla probable.\n"
                "3. **Acciones Técnicas:** exactamente 3 acciones numeradas"
                + (", empezando por el protocolo de paro y bloqueo (LOTO)" if estado == 2 else "")
                + ".\n"
                "4. **Equipo de Seguridad (EPP):** lista del EPP requerido."
            )

        try:
            with st.spinner("Generando con Groq..."):
                modelo_groq = detectar_modelo_groq(api_key)
                client = Groq(api_key=api_key)
                respuesta = client.chat.completions.create(
                    model=modelo_groq,
                    messages=[
                        {"role": "system", "content": prompt_sistema},
                        {"role": "user", "content": prompt_usuario},
                    ],
                    temperature=0.5,
                    max_tokens=1024,
                )
            st.caption(f"⚡ Generado con el modelo: `{modelo_groq}`")
            st.markdown(respuesta.choices[0].message.content)
        except Exception as e:
            st.warning(
                "⚠️ No se pudo generar la Orden de Trabajo con Groq "
                "(clave inválida, límite de peticiones o sin conexión). "
                "El diagnóstico de ML de arriba sigue siendo válido."
            )
            st.caption(f"Detalle técnico: {e}")
