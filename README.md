![MindSync — Machine learning](docs/oa-cover.svg)

# MindSync

![Python · scikit-learn · Streamlit](docs/oa-stack.svg)

Explore how a calendar event’s description, duration, location and time of day influence a Random Forest classifier’s predicted stress category. These estimates are for demonstration only and cannot measure a person’s health.

![MindSync dashboard in demo mode with sample calendar events](docs/dashboard-demo.png)

## Run the dashboard

Open a terminal in the folder containing `requirements.txt`. On Windows PowerShell with Python 3.13:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run frontend/dashboard.py
```

Open [localhost:8501](http://localhost:8501). MindSync starts in **Demo mode** and predicts scores for the bundled sample events. If your copy does not include the trained model files, run `.\.venv\Scripts\python.exe analysis/train_model.py` before launching.

For live events, save your Google OAuth credentials to `googleAPI/credentials.json`, select **Google Calendar**, and click **Refresh Calendar**. The dashboard uses your browser’s timezone, with the machine’s local timezone as a fallback.

---


## How predictions work

![Calendar events → Feature preparation → Random Forest → Streamlit](docs/oa-flow.svg)

Keep OAuth credentials, tokens and event exports private. The repository already tracks output CSVs, so an ignore rule alone cannot prevent local changes from entering a commit. Use demo mode for public presentations. Load only trusted model files.

## Reproduce the offline analysis

With the virtual environment active, run the scripts in order from the repository root. Training replaces local model files and prediction writes to `output/predicted_output.csv`. Use a disposable checkout to preserve existing outputs.

```sh
python analysis/train_model.py
python analysis/predict_model.py
python analysis/evaluate_predictions.py
```

The current training script fits the vectoriser and scaler before the train/test split. The offline prediction script reads the full dataset. The resulting comparison describes that dataset and cannot establish accuracy on unseen events.

For a held-out estimate, split first, fit preprocessing on training rows only and report metrics exclusively on unseen rows.

## Calendar and chart tools

Run `python googleAPI/fetch_predict.py --mode demo` for sample events or use `--mode live` after OAuth setup. The [visualisation scripts](visualization/) generate class distributions, confusion matrices and per-class charts.

[GitHub profile](https://github.com/orjwn) · [Portfolio](https://orjuwanalmotarafi.com/)
