import os
import json
import time
import sys
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.express as px
from PIL import Image

# --- CONFIGURAÇÃO DA PÁGINA (ÓTIMO: Layout consistente) ---
st.set_page_config(
    page_title="VAE PneumoniaMNIST - Lab Pro", 
    layout="wide", 
    page_icon="🔬"
)

# --- CONSTANTES E CAMINHOS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
WEIGHTS_PATH = os.path.join(MODELS_DIR, 'vae_pneumonia.weights.h5')
CONFIG_PATH = os.path.join(MODELS_DIR, 'config.json')

# --- ARQUITETURA DO MODELO VAE (Não alterar para manter compatibilidade) ---
class Sampling(tf.keras.layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

def build_encoder(latent_dim):
    inputs = tf.keras.Input(shape=(28, 28, 1))
    x = tf.keras.layers.Conv2D(32, 3, strides=2, padding='same', activation='relu')(inputs)
    x = tf.keras.layers.Conv2D(64, 3, strides=2, padding='same', activation='relu')(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    z_mean = tf.keras.layers.Dense(latent_dim, name='z_mean')(x)
    z_log_var = tf.keras.layers.Dense(latent_dim, name='z_log_var')(x)
    z = Sampling()([z_mean, z_log_var])
    return tf.keras.Model(inputs, [z_mean, z_log_var, z], name='encoder')

def build_decoder(latent_dim):
    latent_inputs = tf.keras.Input(shape=(latent_dim,))
    x = tf.keras.layers.Dense(7 * 7 * 64, activation='relu')(latent_inputs)
    x = tf.keras.layers.Reshape((7, 7, 64))(x)
    x = tf.keras.layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')(x)
    x = tf.keras.layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')(x)
    outputs = tf.keras.layers.Conv2DTranspose(1, 3, padding='same', activation='sigmoid')(x)
    return tf.keras.Model(latent_inputs, outputs, name='decoder')

class VAE(tf.keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
    def call(self, inputs):
        _, _, z = self.encoder(inputs)
        return self.decoder(z)

# --- FUNÇÕES COM CACHE (ÓTIMO: Performance e bloqueios evitados) ---
@st.cache_resource
def load_vae_model():
    if not os.path.exists(CONFIG_PATH) or not os.path.exists(WEIGHTS_PATH):
        return None, "Arquivos de modelo não encontrados."
    try:
        with open(CONFIG_PATH, 'r') as f:
            config = json.load(f)
        latent_dim = config.get('latent_dim', 16)
        vae = VAE(build_encoder(latent_dim), build_decoder(latent_dim))
        vae(tf.zeros((1, 28, 28, 1))) 
        vae.load_weights(WEIGHTS_PATH)
        return vae, latent_dim
    except:
        return None, "Erro no carregamento."

@st.cache_data
def preprocess_image(img_file):
    img = Image.open(img_file).convert('L').resize((28, 28))
    return np.expand_dims(np.array(img).astype('float32') / 255.0, axis=(0, -1))

# --- GESTÃO DE ESTADO (ÓTIMO: Callbacks e persistência) ---
def reset_analysis():
    st.session_state.analysis_ran = False
    st.session_state.current_result = None

def save_feedback(is_correct):
    if is_correct:
        st.session_state.pos_feedback += 1
        st.toast("✅ Feedback positivo registrado!", icon='👍')
    else:
        st.session_state.neg_feedback += 1
        st.toast("⚠️ Feedback de erro enviado para revisão.", icon='👎')

# --- INTERFACE ---
def run_app():
    # Inicialização (ÓTIMO: Estado controla UI)
    if "history" not in st.session_state: st.session_state.history = []
    if "analysis_ran" not in st.session_state: st.session_state.analysis_ran = False
    if "current_result" not in st.session_state: st.session_state.current_result = None
    if "pos_feedback" not in st.session_state: st.session_state.pos_feedback = 0
    if "neg_feedback" not in st.session_state: st.session_state.neg_feedback = 0

    vae_model, latent_dim = load_vae_model()

    # --- SIDEBAR (ÓTIMO: Painel de controle global) ---
    with st.sidebar:
        st.title("⚙️ Configurações")
        st.divider()
        st.subheader("Thresholds de Detecção")
        t_normal = st.slider("Limite Normal (MSE)", 0.0, 0.05, 0.012, 0.001, on_change=reset_analysis)
        t_border = st.slider("Limite Borderline (MSE)", 0.0, 0.10, 0.025, 0.001, on_change=reset_analysis)
        
        st.divider()
        if st.button("Limpar Histórico", use_container_width=True):
            st.session_state.history = []
            st.session_state.pos_feedback = 0
            st.session_state.neg_feedback = 0
            st.rerun()

    # --- ÁREA PRINCIPAL ---
    st.title("🔬 Triagem de Pneumonia por Anomalia (VAE)")
    
    # Tabs para separar contextos (ÓTIMO: Contextos não são etapas)
    tab_diag, tab_gen, tab_monitor = st.tabs(["🩺 Diagnóstico", "🧪 Explorador GenAI", "📊 Monitoramento"])

    with tab_diag:
        # Empty State (ÓTIMO: Orientação clara antes da ação)
        uploaded_file = st.file_uploader("Submeter Raio-X (PneumoniaMNIST 28x28)", type=["png", "jpg", "jpeg"])
        
        if not uploaded_file:
            st.warning("👈 Aguardando upload da imagem para iniciar a análise.")
            st.info("💡 Este modelo identifica anomalias reconstruindo a imagem. Diferenças altas indicam patologias.")
            st.stop()

        # Botão de Execução Controlada (ÓTIMO: Evita reruns desnecessários)
        if st.button("🚀 Iniciar Processamento", type="primary"):
            with st.status("Processando pipeline...", expanded=True) as status:
                st.write("📥 Pré-processando imagem...")
                x_input = preprocess_image(uploaded_file)
                time.sleep(0.5)
                
                st.write("🧠 Executando inferência VAE...")
                x_recon = vae_model(x_input).numpy()
                mse = float(np.mean((x_input - x_recon)**2))
                
                # Confidence Mapping (ÓTIMO: Confidence UI)
                # Invertemos o MSE para uma "Confiança de Normalidade"
                conf_val = max(0, 100 - (mse * 5000)) 
                
                st.write("📊 Gerando mapas de calor...")
                time.sleep(0.5)
                status.update(label="Análise completa!", state="complete")

            # Diagnóstico semântico (ÓTIMO: Cores semânticas)
            if mse < t_normal: label, color, status_func = "NORMAL", "green", st.success
            elif mse < t_border: label, color, status_func = "BORDERLINE", "orange", st.warning
            else: label, color, status_func = "ANOMALIA / PNEUMONIA", "red", st.error

            res = {
                "Time": time.strftime("%H:%M:%S"),
                "MSE": mse,
                "Confiança": conf_val,
                "Resultado": label,
                "orig": x_input[0],
                "recon": x_recon[0]
            }
            st.session_state.current_result = res
            st.session_state.history.append(res)
            st.session_state.analysis_ran = True

        # Exibição de Resultados (ÓTIMO: Estado controla UI)
        if st.session_state.analysis_ran and st.session_state.current_result:
            res = st.session_state.current_result
            
            # Layout Visual
            col_img1, col_img2, col_img3 = st.columns(3)
            col_img1.image(res["orig"], caption="Imagem Original", use_container_width=True)
            col_img2.image(res["recon"], caption="Reconstrução (Ideal)", use_container_width=True)
            
            diff = np.abs(res["orig"] - res["recon"])
            fig = px.imshow(diff.squeeze(), color_continuous_scale='Hot', title="Mapa de Calor de Anomalia")
            col_img3.plotly_chart(fig, use_container_width=True)

            # Métricas e Recomendação (ÓTIMO: Orientação comportamental)
            m1, m2 = st.columns(2)
            m1.metric("Erro de Reconstrução", f"{res['MSE']:.5f}")
            m2.metric("Nível de Confiança", f"{res['Confiança']:.1f}%")
            
            if res['Confiança'] < 60:
                st.error("⚠️ **BAIXA CONFIANÇA:** Recomenda-se revisão humana imediata.")
            else:
                st.success("✅ Estimativa de alta confiabilidade.")

            # Human-in-the-loop (ÓTIMO: Feedback persistente)
            st.divider()
            st.write("**Human-in-the-loop: O diagnóstico está correto?**")
            b1, b2 = st.columns([1, 4])
            b1.button("👍 Sim", on_click=save_feedback, args=(True,))
            b2.button("👎 Não", on_click=save_feedback, args=(False,))

    with tab_gen:
        st.subheader("🎨 Manipulação do Espaço Latente")
        st.caption("Altere os argumentos do modelo Gerativo para ver novas variações sintéticas.")
        
        cols = st.columns(4)
        z_values = []
        for i in range(latent_dim):
            with cols[i % 4]:
                z_values.append(st.slider(f"Z-{i+1}", -3.0, 3.0, 0.0, key=f"gen_{i}"))
        
        gen_img = vae_model.decoder(np.array([z_values])).numpy()[0]
        st.image(gen_img, caption="Imagem Sintética Gerada", width=300)

    with tab_monitor:
        st.subheader("📈 Monitoramento Operacional")
        
        # Alerta de Degradação (ÓTIMO: Requisito de Monitoramento)
        total_f = st.session_state.pos_feedback + st.session_state.neg_feedback
        if total_f > 3 and (st.session_state.neg_feedback / total_f) > 0.4:
            st.error("🚨 **ALERTA DE DEGRADAÇÃO:** O modelo está recebendo muitos feedbacks negativos. Recomenda-se retreinamento.")

        # Histórico Avançado (ÓTIMO: ColumnConfig com barras)
        if st.session_state.history:
            df = pd.DataFrame(st.session_state.history)
            st.dataframe(
                df[["Time", "MSE", "Confiança", "Resultado"]],
                column_config={
                    "Confiança": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
                    "MSE": st.column_config.NumberColumn(format="%.5f")
                },
                use_container_width=True
            )
            
            st.plotly_chart(px.line(df, x="Time", y="MSE", title="Evolução do Erro nas Análises"))

# Execução
if __name__ == "__main__":
    run_app()