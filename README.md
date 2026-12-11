# AI/ML-Based Integrated Heavy Rainfall Early Warning & Urban Flood System (Bengaluru)

## Setup on Windows (Python 3.10+ & MySQL)
1. Unzip `bengaluru_flood_ews.zip` and open PowerShell inside `bengaluru_flood_ews/`.
2. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. Create the MySQL database in MySQL Workbench or MySQL Command Line Client:
   ```sql
   CREATE DATABASE IF NOT EXISTS bengaluru_flood_db;
   ```
4. Edit `.env` and replace `YOUR_MYSQL_PASSWORD` (and username if not `root`) with your MySQL credentials.
5. Train all models & initialize MySQL tables:
   ```powershell
   python train_all.py
   ```
6. Start the FastAPI backend (Terminal 1):
   ```powershell
   uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
   ```
7. Start the Streamlit dashboard & interactive Bengaluru flood map (Terminal 2):
   ```powershell
   streamlit run src/frontend/app.py
   ```
