# Turbofan Remaining Useful Life

A small machine learning project for estimating the **remaining useful life (RUL)** of turbofan engines from run-to-failure sensor data. It uses the NASA C-MAPSS **FD001** subset, explores the training data in a notebook, and compares two baseline regression models with results tracked in MLflow.

> **Project scope:** this is a baseline workflow for learning and comparison. It does not yet include model tuning, a saved inference pipeline, or a production prediction interface.

## What the project does

Each row in the dataset describes one engine at one operating cycle. The input features are three operating settings and 21 sensor measurements. The target is the number of cycles remaining until that engine reaches the end of its observed run.

The workflow has two parts:

1. `notebooks/01_explore.ipynb` inspects engine lifetimes, feature variation, sensor trajectories, and correlations with RUL.
2. `src/turbofan_rul/train.py` prepares labeled training data, selects the final observed row for each test engine, trains linear regression and random forest baselines, evaluates them with RMSE, and logs each experiment to MLflow.

## Repository layout

```text
.
+-- data/
¦   +-- raw/                   # Local FD001 text files (excluded from Git)
+-- notebooks/
¦   +-- 01_explore.ipynb       # Exploratory analysis and label checks
+-- src/
¦   +-- turbofan_rul/
¦       +-- data.py            # Column definitions, loading, and RUL labels
¦       +-- train.py           # Baseline training and MLflow tracking
+-- .gitignore                 # Excludes local data, MLflow output, and caches
+-- pyproject.toml             # Dependencies and command entry points
+-- uv.lock                    # Locked dependency versions
```

## Dataset

Place the three FD001 files in `data/raw/`:

```text
data/raw/
+-- train_FD001.txt
+-- test_FD001.txt
+-- RUL_FD001.txt
```

The text files are whitespace-separated and have no header. `data.py` assigns these columns, in order:

| Columns | Meaning |
| --- | --- |
| `unit` | Engine identifier |
| `cycle` | Observed operating cycle for that engine |
| `setting_1`–`setting_3` | Operating settings |
| `s_1`–`s_21` | Sensor measurements |

The data files are ignored by Git, so they need to be available locally before running the notebook or training command. This project expects the FD001 files in the layout above.

## How RUL labels are made

For a training row belonging to engine *u* at cycle *t*, the code calculates:

```text
RUL(u, t) = final_observed_cycle(u) - t
```

`add_rul()` finds each engine’s maximum cycle with a grouped transform, subtracts the current cycle, and returns a new DataFrame with a `rul` column. By default, labels are capped at `RUL_CAP = 125`:

```text
rul = min(final_observed_cycle - current_cycle, 125)
```

This means all earlier rows more than 125 cycles from the end receive the same label, while the final row receives RUL 0. The exploration notebook also creates an uncapped label copy for plotting long-term trends.

The test file is treated differently. It contains only the observed prefix of each engine’s history, so its final row is not necessarily at failure. The separate `RUL_FD001.txt` file supplies the true number of cycles remaining after that final observed test row. The training code uses those values as test targets; it does not calculate test RUL from the truncated test histories.

## Exploratory notebook

`notebooks/01_explore.ipynb` contains these analyses:

1. **Load and label:** reads the training file and creates capped labels for modeling plus uncapped labels for plots. `head()` and `tail()` provide quick checks of the loaded table.
2. **Engine lifetime distribution:** finds the final cycle for each engine, prints descriptive statistics, and plots a histogram. This shows how much observed lifetime varies across engines.
3. **Feature standard deviations:** sorts settings and sensor columns by standard deviation. Near-zero variation can flag features for investigation, but by itself does not establish that a feature is useless.
4. **Sensor trajectories:** plots four example sensors (`s_2`, `s_7`, `s_11`, and `s_12`) for the first five engines, once against cycle and once against RUL. The RUL axis is reversed so movement toward failure is easier to read.
5. **Correlation with RUL:** sorts the correlations between each sensor and the capped training target. Correlation is a descriptive linear measure; it does not capture every nonlinear pattern or interaction.
6. **Label assertions:** checks that every training engine has a final-row RUL of zero and that the capped target reaches 125.

The notebook sets `DATA_DIR = Path("../data/raw")`, so run it with the notebook directory as the working directory. For example, from the project root:

```powershell
cd notebooks
uv run --project .. --with jupyterlab jupyter lab 01_explore.ipynb
```

Select the project environment as the notebook kernel if prompted.

## Training and evaluation

### Install the project

The project requires Python 3.12 or later and uses `uv` with the committed lockfile:

```powershell
uv sync
```

### Run both baselines

From the project root:

```powershell
uv run train
```

The same entry point can be called as a module:

```powershell
uv run python -m turbofan_rul.train
```

The training script performs the following steps:

1. Sets MLflow to use the local SQLite database `mlflow.db` and selects the experiment `turbofan-rul-fd001`.
2. Loads `train_FD001.txt` and adds capped RUL labels using the helper described above.
3. Loads `test_FD001.txt`, sorts by engine and cycle, and keeps exactly one row per engine: its latest observed cycle.
4. Loads the one-column `RUL_FD001.txt` target file in its given order. It checks that the number of RUL values equals the number of selected test engines before fitting.
5. Builds the training and test feature matrices from the three settings and 21 sensors, excluding columns listed in `DROP_COLS`. The current list removes `setting_3`, `s_1`, `s_5`, `s_10`, `s_16`, `s_18`, and `s_19`, leaving 17 features. This is a fixed feature choice informed by exploration, not a feature-selection procedure run automatically by the script.
6. Fits `LinearRegression` and `RandomForestRegressor(random_state=42)` on the same features and training labels.
7. Predicts test RUL and calculates root mean squared error (RMSE):

   ```text
   RMSE = sqrt(mean((actual RUL - predicted RUL) ** 2))
   ```

   Lower RMSE means predictions are closer to the provided test targets on average, with larger errors penalized more strongly.
8. Prints each model’s test RMSE and logs the model name, RUL cap, feature count, seed, and RMSE to MLflow. It also logs a `predictions.csv` artifact containing true RUL and rounded predicted RUL for each test engine.

Each model runs in its own MLflow run under the same experiment. The script does not save fitted model objects, tune hyperparameters, or clip test predictions to a valid RUL range. The test target values are used only for evaluation.

### View experiment results

After training, start the MLflow UI from the project root:

```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open the local address printed by MLflow. The database and MLflow artifacts are local outputs and are excluded from Git by `.gitignore`.

## Configuration and implementation notes

- `DATA_DIR` in `train.py` is `data/raw`, relative to the current working directory. Run the command from the project root.
- `RUL_CAP` is defined once in `data.py` and is shared by label generation and MLflow parameter logging.
- `DROP_COLS` is a module-level list in `train.py`; changing it changes the model inputs and logged feature count.
- `SEED = 42` is passed to the random forest. Linear regression has no random seed.
- `run_experiment()` fits a supplied model, computes RMSE, writes prediction rows as a CSV artifact, and logs the metric and parameters inside an MLflow run.
- `load_raw()` expects the standard 26-column FD001 layout. It does not currently validate malformed rows, missing values, or unexpected file variants.

## Dependencies

Runtime dependencies are declared in `pyproject.toml`: pandas and NumPy for tabular data and numeric operations, scikit-learn for regression and metrics, and MLflow for experiment tracking. Matplotlib is used by the exploration notebook. `ipykernel` and `ruff` are listed in the development dependency group.

## Current limitations

- Only the FD001 subset and two baseline regressors are covered.
- Test performance is reported for one fixed train/test split supplied by the dataset; the project does not perform cross-validation or hyperparameter search.
- The training labels are capped at 125, while the provided test RUL targets are used as supplied. Keep this distinction in mind when interpreting the score.
- The current feature exclusions are static and are not validated as optimal.
- Training runs log metrics and predictions, but do not persist a deployable model.