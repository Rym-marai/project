# The Threat Archive

The Threat Archive is a React dashboard backed by a local FastAPI service. The API reads saved experiment results and saved model pipelines; it does not retrain models.

## Requirements

- Windows PowerShell
- Python 3.12 for the setup commands below
- Node.js 22.15.0 or newer, with npm

The frontend package engine requirement is set by `webpack-dev-server`. No environment variables are required.

## Install

Run these commands from the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cd frontend
npm ci
cd ..
```

## Start both services

After installation, run this from the project root:

```powershell
.\start.ps1
```

The script opens separate terminal windows for FastAPI (`http://127.0.0.1:8000`) and the frontend (`http://127.0.0.1:5173`). Close each service in its own terminal window.

## Start services separately

API terminal, from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Frontend terminal:

```powershell
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173`. The frontend proxies `/api` requests to the local API.

## Build and lint

```powershell
cd frontend
npm run build
npm run lint
```

The production bundle is generated in `frontend/dist`.

## Troubleshooting

- If the frontend reports a Node engine error, confirm `node --version` is `v22.15.0` or newer, then reopen PowerShell.
- If saved-model loading or prediction fails, the serialized pipelines may require the same scikit-learn and XGBoost versions used by the training notebook. `requirements.txt` pins scikit-learn to `1.9.0`, but does not pin XGBoost; match both versions to the notebook environment.
- If the dashboard cannot reach the API, check that the API terminal is running and that `http://127.0.0.1:8000/api/health` returns `{"status":"ok"}`. The frontend dev-server proxy targets that local address.
- If either port is already in use, stop the other process using port `8000` or `5173`, then restart the corresponding service.
