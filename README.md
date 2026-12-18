# Perishable Grocery Sales Forecasting

Forecasts perishable grocery sales with LightGBM, Optuna, and MAPIE conformal
prediction.

## Dataset

Uses the **Corporación Favorita Grocery Sales Forecasting** dataset from Kaggle.

- `train.csv` — daily sales records
- `items.csv` — item families, classes, and the `perishable` flag
- `stores.csv` — store location, type, and cluster information

The notebook reads the first 500,000 rows of `train.csv` and filters the records
to perishable items.

## Verified results

The notebook was executed from a clean kernel:

- RMSE: 9.0946
- MAE: 4.1850
- Coverage: 90.72%
- RMSE improvement over mean baseline: 56.81%
- Executed code cells: 28
- Execution errors: 0

## Run the notebook

```powershell
cd C:\Users\ADMIN\Desktop\OT-project
python -m pip install -r requirements.txt
python -m nbconvert --to notebook --execute .\notebook.ipynb --inplace --ExecutePreprocessor.timeout=1200 --ExecutePreprocessor.kernel_name=python3
```

Place `train.csv`, `items.csv`, and `stores.csv` in the project folder before
running. `train.csv` is excluded from Git because it is several gigabytes in
size.

## Run the local application

The Docker container loads the committed model bundle and does not require
`train.csv`.

```powershell
cd C:\Users\ADMIN\Desktop\OT-project
docker compose up --build
```

Open `http://localhost:8501`.

To stop:

```powershell
docker compose down
```
