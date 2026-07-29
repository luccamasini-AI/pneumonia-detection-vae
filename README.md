<h1 align="center">🩺 VAE PneumoniaMNIST - Triage & GenAI Platform</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-Deployed-success?style=for-the-badge" />
</p>

## 📌 Sobre o Projeto
Este projeto consiste em uma plataforma interativa de triagem médica desenvolvida para a disciplina de **Generative AI Advanced Nets & Front End e Mobile Development**. A aplicação utiliza um modelo **Variational Autoencoder (VAE)** treinado no dataset *PneumoniaMNIST* para processar radiografias de tórax em tempo real, fornecendo detecção de anomalias com métricas de confiança e geração de imagens sintéticas no espaço latente.

A arquitetura do projeto foi desenhada sob os princípios de **Machine Learning Operations (MLOps)** e **Human-in-the-Loop**, garantindo que as predições do modelo possam ser contínua e visualmente avaliadas por especialistas.

🌐 **Acesse a Aplicação ao Vivo:** [https://checkpoint1-pneumonia.streamlit.app/](https://checkpoint1-pneumonia.streamlit.app/)

---

## 🚀 Principais Features e Arquitetura técnica

### 🩺 Diagnóstico Assistido por IA (Anomaly Detection)
- **Pipeline de Inferência Otimizada:** Latência simulada focada em UX com indicadores de progresso realistas na extração e reconstrução da imagem.
- **Detecção de Anomalias via MSE:** Mapeamento da discrepância quadrática média entre a imagem original e o output gerado pela VAE.
- **Confidence UI e Visualização Semântica:** Heatmaps interativos (Plotly) e categorização condicional baseada na probabilidade calculada, alertando para necessidades de revisão técnica.
- **Continuous Feedback Loop (Human-in-the-loop):** Interface integrada que permite imputação de feedback humano (True Positive / False Positive) alimentando o banco de sessão em tempo real.

### 🧪 Espaço Latente e GenAI
- Playground interativo para manipulação das dimensões vetoriais de geração $Z$, sintetizando novas radiografias diagnósticas sob demanda através do *Decoder* treinado da VAE.

### 📊 Monitoramento e Analytics
- **Dashboard Operacional:** Histórico robusto utilizando `st.dataframe`, incluindo a quantificação da saúde preditiva.
- **Alarme de Degradação de Modelo (Drift):** Mecanismo de defesa arquitetônico — o sistema avalia constantemente as proporções de feedback negativo humano e autodispara alertas recomendando o retreinamento do modelo.

---

## 🛠️ Instalação e Uso Local

### 1. Clonando o Repositório
```bash
git clone https://github.com/luccamasini-AI/pneumonia-detection-vae.git
cd pneumonia-detection-vae
```

### 2. Ambiente Virtual
Para isolar as dependências, ative um virtual environment Python (recomendado `v3.12+`):
**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```
**Linux/MacOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Executando o App
```bash
pip install -r requirements.txt
streamlit run app.py
```
*Dica de teste:* Você pode utilizar as imagens estáticas geradas na pasta `test_images/` para validar a triagem dos Heatmaps localmente.

---

## 📂 Contribuição e Equipe
Desenvolvido colaborativamente como projeto acadêmico de excelência por:
* **Lucca Phelipe Masini (RM 564121)**
* **Luiz Henrique Poss (RM 562177)**
* **Igor Paixão Sarak (RM 563726)**
* **Bernardo Braga Perobeli (RM 562468)**

