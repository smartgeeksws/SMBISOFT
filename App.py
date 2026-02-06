# App.py
import os
import io
import pandas as pd
import plotly.express as px
import streamlit as st

# =============================
# CONFIG
# =============================
st.set_page_config(page_title="Clientify BI", layout="wide")

# =============================
# REGLAS DE NEGOCIO
# =============================
# Leads NO pauta (excluir del universo pauta).
# OJO: "Referido cliente activo - Redes" NO se excluye (sí cuenta como pauta/redes).
CANALES_EXCLUIDOS = [
    "Referido abogado",
    "Referido cliente activo - Referido",
    "Referido externo",
    "Referido propio",
    "Referido socio",
    "Otro",
]

# =============================
# UTILIDADES DE LECTURA
# =============================
def _read_excel(file_like) -> pd.DataFrame:
    if isinstance(file_like, str):
        return pd.read_excel(file_like)
    data = file_like.read()
    return pd.read_excel(io.BytesIO(data))

def _read_text(file_like, sep=",") -> pd.DataFrame:
    if isinstance(file_like, str):
        return pd.read_csv(file_like, encoding="utf-8", sep=sep)
    data = file_like.read()
    return pd.read_csv(io.BytesIO(data), encoding="utf-8", sep=sep)

def load_file(source, filename: str, csv_sep: str = ",") -> pd.DataFrame:
    ext = os.path.splitext(filename.lower())[1]
    if ext in [".xls", ".xlsx"]:
        return _read_excel(source)
    if ext == ".csv":
        return _read_text(source, sep=",")
    if ext == ".tsv":
        return _read_text(source, sep="\t")
    if ext == ".txt":
        return _read_text(source, sep=csv_sep)
    raise ValueError(f"Formato no soportado: {ext}. Usa .xls/.xlsx/.csv/.tsv/.txt")

# =============================
# NORMALIZACIÓN DE COLUMNAS
# =============================
def _norm(s: str) -> str:
    return str(s).strip().lower().replace("\u00a0", " ").replace("_", " ")

def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    norm_map = {_norm(c): c for c in df.columns}
    for cand in candidates:
        key = _norm(cand)
        if key in norm_map:
            return norm_map[key]
    return None

def month_key(series_dt: pd.Series) -> pd.Series:
    return series_dt.dt.to_period("M").astype(str)  # "YYYY-MM"

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    col_creado = find_column(df, ["creado", "created", "fecha de creacion", "fecha creación", "fecha_creacion"])
    col_prop  = find_column(df, ["propietario", "owner", "vendedor", "asignado a", "assigned to"])
    col_canal = find_column(df, ["canal offline", "canal_offline", "canal", "origen", "source"])

    col_cierre1 = find_column(df, ["Fecha de cierre", "fecha de cierre", "close date", "fecha_cierre"])
    col_cierre2 = find_column(df, ["Fecha de segundo cierre", "fecha de segundo cierre", "second close date", "fecha_segundo_cierre"])

    missing = []
    if not col_creado: missing.append("creado")
    if not col_prop: missing.append("propietario")
    if not col_canal: missing.append("canal offline")
    if not col_cierre1: missing.append("Fecha de cierre")
    if not col_cierre2: missing.append("Fecha de segundo cierre")

    if missing:
        raise KeyError(
            f"Faltan columnas requeridas: {missing}. "
            f"Columnas encontradas: {list(df.columns)}"
        )

    df = df.rename(columns={
        col_creado: "creado",
        col_prop: "propietario",
        col_canal: "canal offline",
        col_cierre1: "Fecha de cierre",
        col_cierre2: "Fecha de segundo cierre",
    })

    # Fechas
    df["creado"] = pd.to_datetime(df["creado"], errors="coerce")
    df["Fecha de cierre_dt"] = pd.to_datetime(df["Fecha de cierre"], errors="coerce", dayfirst=True)
    df["Fecha de segundo cierre_dt"] = pd.to_datetime(df["Fecha de segundo cierre"], errors="coerce", dayfirst=True)

    # Texto limpio
    df["propietario"] = df["propietario"].astype(str).str.strip()
    df["canal offline"] = df["canal offline"].astype(str).str.strip()

    # Filas útiles
    df = df[~df["propietario"].isin(["", "nan", "None"])]

    return df

# =============================
# CÁLCULO EFICIENCIA (TU LÓGICA FINAL)
# =============================
def compute_efficiency(df: pd.DataFrame, selected_month: str):
    """
    selected_month = "YYYY-MM"

    Denominador:
      - leads de pauta creados en selected_month
      - (pauta = NOT in CANALES_EXCLUIDOS)

    Numerador:
      - cierres ocurridos en selected_month (cierre1 + cierre2)
      - SOLO de leads de pauta (mismo universo pauta), aunque se hayan creado en otros meses
    """
    df = df.copy()

    df["mes_creado"] = month_key(df["creado"])
    df["mes_cierre1"] = month_key(df["Fecha de cierre_dt"])
    df["mes_cierre2"] = month_key(df["Fecha de segundo cierre_dt"])

    # Universo pauta (en todo el dataset)
    pauta_all = df[~df["canal offline"].isin(CANALES_EXCLUIDOS)].copy()

    # Denominador: pauta creados en el mes (por propietario)
    pauta_creados_mes = pauta_all[pauta_all["mes_creado"] == selected_month].copy()
    asignados = (
        pauta_creados_mes.groupby("propietario", as_index=False)
        .size()
        .rename(columns={"size": "leads_pauta"})
    )

    # Numerador: cierres ocurridos en el mes (por propietario), solo para pauta
    pauta_all["cierres_mes"] = (
        (pauta_all["mes_cierre1"] == selected_month).astype(int) +
        (pauta_all["mes_cierre2"] == selected_month).astype(int)
    )
    cierres_mes_df = pauta_all[pauta_all["cierres_mes"] > 0].copy()

    cierres_por_prop = (
        cierres_mes_df.groupby("propietario", as_index=False)["cierres_mes"]
        .sum()
        .rename(columns={"cierres_mes": "cierres"})
    )

    # Unir (outer para no “perder” vendedores con cierres pero 0 leads en el mes)
    out = asignados.merge(cierres_por_prop, on="propietario", how="outer")
    out["leads_pauta"] = out["leads_pauta"].fillna(0).astype(int)
    out["cierres"] = out["cierres"].fillna(0).astype(int)

    out["eficiencia"] = (out["cierres"] / out["leads_pauta"]).where(out["leads_pauta"] > 0, 0) * 100
    out = out.sort_values("eficiencia", ascending=False)

    return out, pauta_creados_mes, cierres_mes_df

# =============================
# UI HELPERS
# =============================
MESES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril",
    5: "Mayo", 6: "Junio", 7: "Julio", 8: "Agosto",
    9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"
}

def ym_to_label(ym: str) -> str:
    # ym = "YYYY-MM"
    y, m = ym.split("-")
    return f"{MESES.get(int(m), m)} {y}"

def build_available_year_month(df: pd.DataFrame):
    # Basado en CREADO (porque el “mes” de análisis es el mes seleccionado)
    df_tmp = df.copy()
    df_tmp = df_tmp[df_tmp["creado"].notna()]
    df_tmp["ym"] = month_key(df_tmp["creado"])
    yms = sorted(df_tmp["ym"].dropna().unique().tolist())
    years = sorted({int(x.split("-")[0]) for x in yms})
    months_by_year = {}
    for ym in yms:
        y, m = ym.split("-")
        y = int(y); m = int(m)
        months_by_year.setdefault(y, set()).add(m)
    # convertir sets a listas ordenadas
    months_by_year = {y: sorted(list(ms)) for y, ms in months_by_year.items()}
    return years, months_by_year

# =============================
# SIDEBAR: carga + menú
# =============================
with st.sidebar:
    st.header("📁 Cargar datos")

    uploaded = st.file_uploader(
        "Sube tu export de Clientify",
        type=["xls", "xlsx", "csv", "tsv", "txt"]
    )

    csv_sep = ","
    if uploaded and uploaded.name.lower().endswith(".txt"):
        csv_sep = st.text_input("Separador para .txt", value=",")

    st.divider()
    st.header("🧭 Módulos")

    # “Botones” tipo menú en lateral
    module = st.radio(
        label="",
        options=[
            "Eficiencia Vendedores",
            "Indicadores Marketing",
            "Datos estadísticos cierre",
        ],
        index=0
    )

# =============================
# MAIN: exigir archivo primero
# =============================
if not uploaded:
    st.info("👈 Primero sube el archivo en la barra izquierda. Luego podrás elegir el módulo y el periodo.")
    st.stop()

# Cargar + procesar con animación
with st.spinner("Cargando y procesando el archivo..."):
    df_raw = load_file(uploaded, uploaded.name, csv_sep=csv_sep)
    df = preprocess(df_raw)

# =============================
# CONTENIDO POR MÓDULO
# =============================
if module == "Eficiencia Vendedores":
    st.subheader("Eficiencia por vendedor")

    # Año/Mes dropdown
    years, months_by_year = build_available_year_month(df)

    if not years:
        st.warning("No se encontraron fechas válidas en la columna 'creado'.")
        st.stop()

    # Selección de año/mes
    colA, colB = st.columns(2)

    with colA:
        sel_year = st.selectbox("Año", years, index=len(years)-1)

    with colB:
        available_months = months_by_year.get(sel_year, [])
        # Mostrar meses como nombre
        month_labels = [f"{m:02d} - {MESES[m]}" for m in available_months]
        if not available_months:
            st.warning("No hay meses disponibles para ese año.")
            st.stop()
        sel_month_label = st.selectbox("Mes", month_labels, index=len(month_labels)-1)
        sel_month = int(sel_month_label.split(" - ")[0])

    selected_ym = f"{sel_year}-{sel_month:02d}"

    with st.spinner(f"Calculando eficiencia para {ym_to_label(selected_ym)}..."):
        res, pauta_creados_mes, cierres_mes_df = compute_efficiency(df, selected_ym)

    # KPIs
    total_leads_pauta = int(pauta_creados_mes.shape[0])
    total_cierres = int(cierres_mes_df["cierres_mes"].sum()) if "cierres_mes" in cierres_mes_df.columns else 0
    eff_total = (total_cierres / total_leads_pauta * 100) if total_leads_pauta else 0

    k1, k2, k3 = st.columns(3)
    k1.metric("Leads pauta creados (mes)", f"{total_leads_pauta:,}")
    k2.metric("Cierres pauta ocurridos (mes)", f"{total_cierres:,}")
    k3.metric("Eficiencia total", f"{eff_total:.1f}%")

    st.divider()

    if res.empty:
        st.info("No hay resultados para el periodo seleccionado.")
        st.stop()

    # Gráfico (IMPORTANTE: px.bar)
    fig = px.bar(
        res,
        x="propietario",
        y="eficiencia",
        hover_data=["leads_pauta", "cierres"],
        title=f"Eficiencia por Propietario — {ym_to_label(selected_ym)}",
    )
    fig.update_layout(xaxis_title="Propietario", yaxis_title="Eficiencia (%)")
    st.plotly_chart(fig, use_container_width=True)

    # Tabla
    res_show = res.copy()
    res_show["eficiencia"] = res_show["eficiencia"].round(1)
    res_show = res_show.rename(columns={
        "leads_pauta": "Leads pauta creados (mes)",
        "cierres": "Cierres pauta (mes)",
        "eficiencia": "Eficiencia (%)"
    })
    st.dataframe(res_show, use_container_width=True)

    with st.expander("📌 Reglas usadas (auditoría)"):
        st.write("**Denominador:** leads de pauta creados en el mes seleccionado (por `creado`).")
        st.write("**Universo pauta:** registros cuyo `canal offline` NO esté en:")
        st.write(CANALES_EXCLUIDOS)
        st.write("**Numerador:** cierres ocurridos en el mes seleccionado usando:")
        st.write("- Fecha de cierre (si cae en el mes = +1)")
        st.write("- Fecha de segundo cierre (si cae en el mes = +1)")
        st.info("Se cuentan cierres de leads creados en otros meses, siempre que sean pauta/redes.")

elif module == "Indicadores Marketing":
    st.subheader("Indicadores Marketing")
    st.info("Módulo en construcción. Aquí vamos a poner KPIs tipo: CPL, CPA, conversión por canal, lead velocity, etc.")

elif module == "Datos estadísticos cierre":
    st.subheader("Datos estadísticos cierre")
    st.info("Módulo en construcción. Aquí podemos sacar: distribución de tiempos a cierre, tasa de doble cierre, % cierres por vendedor, etc.")
