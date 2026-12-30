@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Dang khoi dong Chatbot Dien ha ap (Streamlit)...
echo Giu nguyen cua so nay khi dang dung. Bam Ctrl+C de tat.
echo.
"C:\Users\HUY\AppData\Local\Python\pythoncore-3.15-64\python.exe" -m streamlit run chatbot_dien_app.py
pause
