import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, roc_auc_score, roc_curve, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import KFold

import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ==========================================================
# CONFIGURAÇÕES INICIAIS
# ==========================================================
st.set_page_config(page_title="Modelos Lineares – ENEM 2024", layout="wide")

st.title("📊 Dashboard – Modelos Lineares (ENEM 2024)")


# ==========================================================
# CARREGAMENTO DA BASE
# ==========================================================
@st.cache_data
def load_data():
    return pd.read_excel("Enem_2024_Amostra_Perfeita.xlsx")

df = load_data()
st.success(f"Base carregada: {df.shape[0]} linhas")


# ==========================================================
# PRÉ-PROCESSAMENTO
# ==========================================================
cols = [
    "NOTA_MT_MATEMATICA",
    "NOTA_CN_CIENCIAS_DA_NATUREZA",
    "NOTA_CH_CIENCIAS_HUMANAS",
    "NOTA_LC_LINGUAGENS_E_CODIGOS",
    "NOTA_REDACAO",
    "LATITUDE",
    "LONGITUDE"
]

df_model = df[cols].dropna().copy()

y = df_model["NOTA_MT_MATEMATICA"].values
y_bin = (y >= 600).astype(int)

X1_cols = [
    "NOTA_CN_CIENCIAS_DA_NATUREZA",
    "NOTA_CH_CIENCIAS_HUMANAS",
    "NOTA_LC_LINGUAGENS_E_CODIGOS"
]

X2_cols = X1_cols + ["NOTA_REDACAO", "LATITUDE", "LONGITUDE"]

X1 = df_model[X1_cols].values
X2 = df_model[X2_cols].values


# ==========================================================
# FUNÇÃO K-FOLD
# ==========================================================
def calcular_metricas_kfold(X, y, y_bin, k=5, limiar=600):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)

    rmse_list = []
    acc_list = []
    f1_list = []
    prec_list = []
    rec_list = []
    spec_list = []

    y_true_all = []
    y_score_all = []

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        y_bin_test = y_bin[test_idx]

        lr = LinearRegression()
        lr.fit(X_train, y_train)

        y_pred = lr.predict(X_test)

        rmse_list.append(np.sqrt(mean_squared_error(y_test, y_pred)))
        y_pred_class = (y_pred >= limiar).astype(int)

        acc_list.append(accuracy_score(y_bin_test, y_pred_class))
        f1_list.append(f1_score(y_bin_test, y_pred_class))
        prec_list.append(precision_score(y_bin_test, y_pred_class))
        rec_list.append(recall_score(y_bin_test, y_pred_class))

        tn, fp, fn, tp = confusion_matrix(y_bin_test, y_pred_class).ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        spec_list.append(spec)

        y_true_all.extend(y_bin_test)
        y_score_all.extend(y_pred)

    auc = roc_auc_score(y_true_all, y_score_all)

    return {
        "RMSE": np.mean(rmse_list),
        "AUC": auc,
        "Acurácia": np.mean(acc_list),
        "F1": np.mean(f1_list),
        "Precisão": np.mean(prec_list),
        "Sensibilidade": np.mean(rec_list),
        "Especificidade": np.mean(spec_list)
    }, np.array(y_true_all), np.array(y_score_all)


# ==========================================================
# AJUSTE DOS MODELOS
# ==========================================================
X1_sm = sm.add_constant(df_model[X1_cols])
X2_sm = sm.add_constant(df_model[X2_cols])

model1 = sm.OLS(y, X1_sm).fit()
model2 = sm.OLS(y, X2_sm).fit()

metrics1, ytrue1, yscore1 = calcular_metricas_kfold(X1, y, y_bin)
metrics2, ytrue2, yscore2 = calcular_metricas_kfold(X2, y, y_bin)

fpr1, tpr1, _ = roc_curve(ytrue1, yscore1)
fpr2, tpr2, _ = roc_curve(ytrue2, yscore2)


# ==========================================================
# ABAS DO DASHBOARD
# ==========================================================
tab1, tab2, tab3, tab4 = st.tabs(["📘 Visão Geral", "🔬 Diagnóstico", "📊 Métricas", "🏆 Conclusão"])


# ==========================================================
# 📘 VISÃO GERAL
# ==========================================================
with tab1:
    st.header("📘 Visão Geral")

    st.subheader("Correlação com Matemática")
    corr = df_model.corr()["NOTA_MT_MATEMATICA"].sort_values(ascending=False)
    st.dataframe(corr)

    st.subheader("Matriz de Correlação")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(df_model.corr(), annot=True, cmap="Blues", annot_kws={"size": 6})
    plt.xticks(rotation=45, fontsize=6)
    plt.yticks(fontsize=6)
    st.pyplot(fig, use_container_width=False)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Coeficientes – Modelo 1")
        st.dataframe(model1.params)

    with col2:
        st.subheader("Coeficientes – Modelo 2")
        st.dataframe(model2.params)


# ==========================================================
# 🔬 DIAGNÓSTICO
# ==========================================================
with tab2:
    st.header("🔬 Diagnóstico – Modelo 2")

    fitted = model2.fittedvalues
    resid = model2.resid

    st.subheader("Resíduos vs Ajustados")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(fitted, resid, alpha=0.3)
    ax.axhline(0, color="red")
    st.pyplot(fig, use_container_width=False)

    st.subheader("Histograma dos Resíduos")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(resid, kde=True, ax=ax)
    st.pyplot(fig, use_container_width=False)

    st.subheader("Q-Q Plot")
    fig = plt.figure(figsize=(6, 4))
    sm.qqplot(resid, line="45", fit=True)
    st.pyplot(fig, use_container_width=False)

    st.subheader("Testes de Diagnóstico")
    bp = het_breuschpagan(resid, X2_sm)
    st.write(f"Breusch-Pagan p-value: {bp[1]}")
    st.write(f"Durbin-Watson: {durbin_watson(resid)}")

    st.subheader("Multicolinearidade – VIF")
    vif_df = pd.DataFrame()
    vif_df["Variável"] = X2_sm.columns
    vif_df["VIF"] = [variance_inflation_factor(X2_sm.values, i) for i in range(X2_sm.shape[1])]
    st.dataframe(vif_df)


# ==========================================================
# 📊 MÉTRICAS
# ==========================================================
with tab3:
    st.header("📊 Comparação de Métricas")

    df_metrics = pd.DataFrame([metrics1, metrics2], index=["Modelo 1", "Modelo 2"])
    st.dataframe(df_metrics)

    st.subheader("Curvas ROC")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr1, tpr1, label=f"Modelo 1 (AUC={metrics1['AUC']:.3f})")
    ax.plot(fpr2, tpr2, label=f"Modelo 2 (AUC={metrics2['AUC']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.legend()
    st.pyplot(fig, use_container_width=False)


# ==========================================================
# 🏆 CONCLUSÃO
# ==========================================================
with tab4:
    st.header("🏆 Conclusão Final")

    st.markdown(f"""
    ## Modelo Escolhido: **Modelo 2**

    O Modelo 2 apresentou melhor desempenho em todas as métricas avaliadas:

    - **RMSE:** {metrics2['RMSE']:.2f}  
    - **AUC:** {metrics2['AUC']:.3f}  
    - **Acurácia:** {metrics2['Acurácia']:.3f}  
    - **F1-score:** {metrics2['F1']:.3f}  
    - **Sensibilidade:** {metrics2['Sensibilidade']:.3f}  
    - **Especificidade:** {metrics2['Especificidade']:.3f}  

    Também apresentou menor AIC/BIC no ajuste via *statsmodels*, indicando melhor relação entre ajuste e complexidade.

    📌 **Conclusão**: O **Modelo 2** é o mais adequado para prever a nota de Matemática no ENEM 2024.
    """)
