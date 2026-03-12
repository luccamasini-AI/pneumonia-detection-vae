@echo off
setlocal enabledelayedexpansion

title Inicializador VAE Pneumonia

echo ======================================================
echo   INICIALIZADOR AUTOMATICO - VAE PNEUMONIA
echo ======================================================

:: Verifica se a pasta venv existe (sem usar parenteses no IF para evitar erros)
if exist "venv\Scripts\activate.bat" goto :START_APP

:CREATE_VENV
echo [1/3] Criando Ambiente Virtual...
python -m venv venv
if errorlevel 1 (
    echo ERRO: O Python nao esta instalado ou nao esta no PATH.
    pause
    exit
)

:START_APP
echo [2/3] Ativando ambiente e instalando dependencias...
call "venv\Scripts\activate.bat"

:: Garante que o pip instale o que esta no requirements
python -m pip install --upgrade pip
pip install -r requirements.txt

echo [3/3] Iniciando o Streamlit...
echo ======================================================
streamlit run app.py

pause