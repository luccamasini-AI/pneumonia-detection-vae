# 🔬 VAE PneumoniaMNIST - Lab Pro

Este projeto é referente ao **CheckPoint 1** da disciplina **Generative AI Advanced Nets & Front End e Mobile Development**. O objetivo principal é desenvolver uma interface interativa em Streamlit para o modelo Variational Autoencoder (VAE) treinado no dataset PneumoniaMNIST, permitindo a detecção de anomalias em radiografias de tórax e também com fins de geração de imagens diagnósticas usando Inteligência Artificial.

## 📂 Organização da Equipe
Este projeto foi desenvolvido pelo grupo:
* **Lucca Phelipe Masini (RM 564121)**
* **Luiz Henrique Poss (RM 562177)**
* **Igor Paixão Sarak (RM 563726)**
* **Bernardo Braga Perobeli (RM 562468)**

## 💡 Contato / Deploy
- Link do Deploy no Streamlit: [https://checkpoint1-pneumonia.streamlit.app/](https://checkpoint1-pneumonia.streamlit.app/)

## 📋 Funcionalidades

A aplicação possui três abas principais projetadas para separar o fluxo em contextos específicos:

### 1. 🩺 Diagnóstico
- Upload de imagens de raio-x (28x28).
- Processamento e Inferência utilizando um pipeline avançado do Streamlit que simula latência com indicadores de progresso visual.
- Detecção e Mapeamento de anomalias (Heatmap) baseados no Erro Quadrático Médio (MSE).
- **Confidence UI:** Diferencia diagnósticos Normais, Borderlines e de Anomalia em escalas de cores com recomendação para atuação especializada.
- **Human-in-the-loop:** Um botão iterativo para feedback do diagnóstico, auxiliando no monitoramento do modelo em tempo real.

### 2. 🧪 Explorador GenAI
- Experimentação do espaço latente através de variação nos sliders do modelo gerativo (Z-Values).
- Geração sintética e dinâmica de imagens das radiografias baseadas nos parâmetros de threshold configurados.

### 3. 📊 Monitoramento
- Uma aba inteira dedicada a monitorar os dados processados e feedbacks humanos (`st.dataframe` com histórico, `st.plotly_chart` e `st.metric`).
- **Alerta de Degradação:** Sistema automatizado de alerta visual com indicativos na tela que avisa sobre possíveis necessidades de retreinamento do VAE, baseado num volume maior de falsos positivos na base de feedbacks do Human-in-the-loop.

## 🚀 Como Executar Localmente

### Pré-requisitos
Certifique-se de ter o Python instalado na sua máquina. A versão recomendada é superior a 3.8. Além disso, o pacote `pip` e `venv` devem estar utilizáveis.

### 1. Clone o repositório
```bash
git clone https://github.com/SEU_USUARIO/CheckPoint_VAE_Pneumonia.git
cd CheckPoint_VAE_Pneumonia
```

*(Nota: Lembre-se de substituir o link pelo seu repositório original do GitHub antes de entregar o projeto).*

### 2. Crie e Ative um Ambiente Virtual
**No Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**No Linux/MacOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Instale as Dependências
Com o ambiente ativado, instale os pacotes requeridos:
```bash
pip install -r requirements.txt
```

### 4. Execute a Aplicação
Inicie a interface Streamlit via linha de comando ou, se preferir, use o atalho `iniciar_projeto.bat` dependendo da configuração da sua IDE e SO:
```bash
streamlit run app.py
```

