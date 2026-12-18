# Perishable Grocery Sales Forecasting

An end-to-end Jupyter notebook that forecasts perishable grocery sales using
LightGBM, Optuna, and MAPIE conformal prediction.

## Verified results

The current notebook was executed from a clean kernel:

- RMSE: 9.0946
- MAE: 4.1850
- Coverage: 90.72%
- RMSE improvement over mean baseline: 56.81%
- Executed code cells: 28
- Execution errors: 0

## Local setup

```powershell
cd C:\Users\ADMIN\Desktop\OT-project
python -m pip install -r requirements.txt
python -m nbconvert --to notebook --execute .\notebook.ipynb --inplace --ExecutePreprocessor.timeout=1200 --ExecutePreprocessor.kernel_name=python3
```

The notebook requires `train.csv`, `items.csv`, and `stores.csv` in the project
folder. `train.csv` is intentionally excluded from Git because it is several
gigabytes in size. Obtain it from the Corporacion Favorita Kaggle dataset and
place it in this folder before running the notebook.

## Git setup

The project folder is designed to be its own Git repository:

```powershell
cd C:\Users\ADMIN\Desktop\OT-project
git init -b main
git add .
git commit -m "Initial commit: grocery forecasting notebook"
git remote add origin <YOUR_GITHUB_REPOSITORY_URL>
git push -u origin main
```

## Deployment recommendation

The repository now includes a local Docker deployment with a Streamlit interface.
The container loads a saved model and does not require the multi-gigabyte
`train.csv` file.

### Build and run locally

```powershell
cd C:\Users\ADMIN\Desktop\OT-project
docker compose up --build
```

Open `http://localhost:8501`.

The Docker image uses the committed `model_bundle.joblib`. To regenerate that
artifact from the local `train.csv`, run:

```powershell
python .\export_model.py
```

To stop:

```powershell
docker compose down
```

For a public cloud demonstration, a Streamlit application can later be deployed
to Hugging Face Spaces or Streamlit Community Cloud. That is optional and
requires cloud hosting.
