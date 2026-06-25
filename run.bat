@echo off
echo Starting Hybrid RAG Project...

REM Check if venv exists
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)

echo Activating virtual environment and installing dependencies...
call .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirement.txt

echo.
echo Launching Streamlit UI...
python -m streamlit run streamlit_app.py

pause
