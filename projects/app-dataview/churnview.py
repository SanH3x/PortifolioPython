"""Dashboard dinâmico de churn do Spotify.

Rodar:  streamlit run modelchurn.py
Requer: pip install streamlit plotly pandas scikit-learn==1.6.1
        (o .pkl foi salvo com sklearn 1.6.1; outra versão pode falhar ao carregar)
"""
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

MODEL_PATH = "modelchurn.pkl"

st.set_page_config(page_title="Churn Spotify", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


pipe = load_model()
pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
num_cols = list(pre.named_transformers_["num"].feature_names_in_)
cat_cols = list(pre.named_transformers_["cat"].feature_names_in_)
scaler = pre.named_transformers_["num"].named_steps["scaler"]
cats = dict(zip(cat_cols, pre.named_transformers_["cat"].named_steps["onehot"].categories_))
# Faixa de cada variável numérica reconstruída a partir do StandardScaler do próprio .pkl
ranges = {c: (m - 1.7 * s, m + 1.7 * s) for c, m, s in zip(num_cols, scaler.mean_, scaler.scale_)}
features = list(pipe.feature_names_in_)


@st.cache_data
def synthetic(n: int, seed: int) -> pd.DataFrame:
    # shortcut: dados sintéticos (uniforme), pois o .pkl não guarda o dataset; suba um CSV real na sidebar
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.uniform(*ranges[c], n) for c in num_cols})
    for c in ("age", "user_id"):
        df[c] = df[c].round().astype(int)
    for c in cat_cols:
        df[c] = rng.choice(cats[c], n)
    return df[features]


st.title("Churn Spotify: gráficos dinâmicos")

# ---------- sidebar: fonte dos dados ----------
up = st.sidebar.file_uploader("CSV real (opcional)", type="csv")
if up:
    data = pd.read_csv(up)
    missing = set(features) - set(data.columns)
    if missing:
        st.error(f"Faltam colunas no CSV: {sorted(missing)}")
        st.stop()
else:
    n = st.sidebar.slider("Usuários sintéticos", 500, 20000, 5000, 500)
    data = synthetic(n, st.sidebar.number_input("Seed", value=42, step=1))
    st.sidebar.caption("Sem CSV: população sintética gerada a partir dos parâmetros do modelo.")

data = data.copy()
data["prob_churn"] = pipe.predict_proba(data[features])[:, 1]
thr = st.sidebar.slider("Limiar de churn", 0.05, 0.95, 0.5, 0.05)
data["pred"] = (data["prob_churn"] >= thr).astype(int)

tab1, tab2, tab3 = st.tabs(["Importância das variáveis", "População", "Simulador de usuário"])

# ---------- 1: importância (real, vem do modelo) ----------
with tab1:
    imp = pd.Series(clf.feature_importances_, index=pre.get_feature_names_out())
    # soma as colunas one-hot de volta na variável original
    orig = imp.groupby(lambda k: next((c for c in features if k.split("__", 1)[1].startswith(c)), k)).sum()
    by_group = st.radio("Nível", ["Variável original", "Coluna transformada"], horizontal=True)
    s = (orig if by_group == "Variável original" else imp).sort_values().tail(20)
    st.plotly_chart(px.bar(s, orientation="h", labels={"value": "Importância", "index": ""}), width="stretch")

# ---------- 2: população ----------
with tab2:
    c1, c2, c3 = st.columns(3)
    c1.metric("Usuários", f"{len(data):,}")
    c2.metric("Churn previsto", f"{data['pred'].mean():.1%}")
    c3.metric("Prob. média", f"{data['prob_churn'].mean():.1%}")

    left, right = st.columns(2)
    hist = px.histogram(data, x="prob_churn", nbins=40, title="Distribuição da probabilidade de churn")
    hist.add_vline(x=thr, line_dash="dash")
    left.plotly_chart(hist, width="stretch")

    seg = right.selectbox("Churn por segmento", cat_cols)
    agg = data.groupby(seg)["pred"].mean().reset_index()
    right.plotly_chart(px.bar(agg, x=seg, y="pred", labels={"pred": "Taxa de churn"}), width="stretch")

    x = st.selectbox("Variável numérica", [c for c in num_cols if c != "user_id"])
    color = st.selectbox("Cor", [None] + cat_cols)
    st.plotly_chart(
        px.box(data, x=color, y=x, color=color, title=f"{x} por segmento")
        if color else px.histogram(data, x=x, color=data["pred"].map({0: "fica", 1: "churn"}), barmode="overlay", opacity=0.6),
        width="stretch",
    )

    if "churn" in data.columns:  # só com CSV real que traga o rótulo
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(data["churn"], data["pred"])
        st.plotly_chart(px.imshow(cm, text_auto=True, x=["fica", "churn"], y=["fica", "churn"],
                                  labels=dict(x="Previsto", y="Real"), title="Matriz de confusão"),
                        width="stretch")

# ---------- 3: simulador ----------
with tab3:
    st.caption("Ajuste um usuário e veja a probabilidade de churn e a curva de sensibilidade.")
    cols = st.columns(4)
    user = {}
    for i, c in enumerate(features):
        box = cols[i % 4]
        if c in cats:
            user[c] = box.selectbox(c, cats[c])
        else:
            lo, hi = ranges[c]
            user[c] = box.slider(c, float(round(lo)), float(round(hi)), float(round((lo + hi) / 2)))
    row = pd.DataFrame([user])
    p = pipe.predict_proba(row)[0, 1]

    g1, g2 = st.columns([1, 2])
    gauge = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                                   title={"text": "Prob. de churn"},
                                   gauge={"axis": {"range": [0, 100]}, "threshold": {"value": thr * 100, "line": {"width": 4}}}))
    g1.plotly_chart(gauge, width="stretch")

    var = g2.selectbox("Variar", [c for c in num_cols if c != "user_id"])
    grid = np.linspace(*ranges[var], 50)
    sweep = pd.concat([row] * len(grid), ignore_index=True)
    sweep[var] = grid
    curve = px.line(x=grid, y=pipe.predict_proba(sweep)[:, 1], labels={"x": var, "y": "Prob. de churn"})
    curve.add_trace(go.Scatter(x=[user[var]], y=[p], mode="markers", marker={"size": 12}, name="usuário"))
    g2.plotly_chart(curve, width="stretch")
    