@echo off
echo ======================================
echo Criando ambiente virtual...
python -m venv venv

echo ======================================
echo Ativando ambiente virtual...
call venv\Scripts\activate.bat

echo ======================================
echo Instalando bibliotecas principais...
pip install --upgrade pip
pip install opencv-python face_recognition

echo ======================================
echo Instalando modelos de reconhecimento...
pip install git+https://github.com/ageitgey/face_recognition_models

echo ======================================
echo Tudo pronto! Execute seu script com:
echo.
echo venv\Scripts\activate
echo python main.py
echo.
pause 