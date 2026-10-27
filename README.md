# Pakistan House Price Prediction — How to Run

Machine Learning course project — Umer Shafqat (SAP ID 70178626), The University of Lahore.

## Quick start — predict WITHOUT training (models already included)

The folder `saved_models/` already contains the trained model (Gradient Boosting, test R² 0.991 on log-price, typical error 13.9%).
You do **not** need to run the training notebook to predict.

```powershell
cd C:\Users\umers\Downloads\Pakistan_House_Price_Prediction
venv\Scripts\activate
cd Pakistan_House_Price_Prediction
python predict.py
```
Menu: `1` = new prediction, `2` = view past predictions, `3` = model info, `4` = exit.
Every prediction is saved to `prediction_history.csv` (open it in Excel any time).

**See inside the saved models:** `.joblib` and `.pt` files are binary, so VS Code cannot display them (do not click "Open Anyway"). Run this instead:
```powershell
python show_models.py
```
It prints the model type and settings, typical error, features, training medians, cities and locations.

Or open **`Predict_Only.ipynb`** in VS Code and click **Run All** — it loads the saved model in seconds and never trains.

Re-run `Pakistan_House_Price_Prediction.ipynb` only if you want to retrain (it overwrites `saved_models/`).
The models were trained with scikit-learn 1.9.1; if loading fails because your version is different, run
`pip install scikit-learn==1.9.1` or retrain once with the main notebook.

---

## Folder contents

```
Pakistan_House_Price_Prediction/
├── Pakistan_House_Price_Prediction.ipynb   ← the project notebook (code + explanations)
├── requirements.txt                        ← list of Python libraries
├── setup_windows.bat                       ← one-time setup (Windows, double-click)
├── run_notebook.bat                        ← opens the notebook (Windows, double-click)
├── predict.py                              ← enter your own property and get the price (no training)
├── Predict_Only.ipynb                      ← notebook version of prediction, no training
├── show_models.py                          ← prints what is inside the saved models
├── predict.bat                             ← double-click to run predict.py (Windows)
├── README.md                               ← this guide
├── make_noisy_dataset.py                   ← script that created the noisy dataset
├── data/
│   ├── zameen-noisy.csv                    ← project dataset used by the notebook (171,814 rows, with noise)
│   └── noise_report.txt                    ← list of injected missing values / outliers / noise
└── saved_models/                           ← ALREADY TRAINED models (preprocessor, best model, metadata)
```

---

## Step 1 — Install Python (only once)

1. Go to https://www.python.org/downloads/ and install **Python 3.11** (3.10–3.12 also work).
2. On the first install screen, **tick "Add python.exe to PATH"**, then click *Install Now*.
3. Check: open **Command Prompt** and type `python --version`. It should print `Python 3.11.x`.

## Step 2 — Unzip the project

Right-click the zip → **Extract All** → choose a simple path such as `D:\ML_Project\`.
Avoid very long paths or OneDrive folders.

## Step 3 — Dataset (already included)

The project uses **only `data/zameen-noisy.csv`** (171,814 rows). It was built from the real Kaggle Zameen.com dataset
(https://www.kaggle.com/datasets/huzzefakhan/zameencom-property-data-pakistan) by adding missing values, outliers,
typos (UPPER/lower case, extra spaces), invalid values, corrupted dates and duplicates, so that the cleaning steps
have real problems to fix. Details are in `data/noise_report.txt`; the script used is `make_noisy_dataset.py`.

## Step 4 — Install the libraries (only once)

### Option A — Easy (Windows)
Double-click **`setup_windows.bat`**. Wait until it says **Setup complete** (about 5 minutes).

### Option B — Manual (Command Prompt, any OS)
```bat
cd D:\ML_Project\Pakistan_House_Price_Prediction
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install --no-cache-dir -r requirements.txt
```
(On macOS/Linux use `source venv/bin/activate` instead of `venv\Scripts\activate`.)

## Step 5 — Run the notebook

### Option A — Browser (Jupyter)
Double-click **`run_notebook.bat`**. Jupyter opens in your browser.
Then click **Run → Run All Cells** (or **Kernel → Restart & Run All**).

### Option B — VS Code
1. Install the **Python** and **Jupyter** extensions in VS Code.
2. **File → Open Folder** → select `Pakistan_House_Price_Prediction`.
3. Open `Pakistan_House_Price_Prediction.ipynb`.
4. Top-right **Select Kernel** → *Python Environments* → choose **`venv`** (or "Python (house-price-ml)").
5. Click **Run All**.

**Total run time:** about 8–15 minutes on a normal laptop (no GPU needed).
The slowest parts are Random Forest tuning (Section 8.3) and the PyTorch neural networks (Section 9).
Run the cells **in order**; each cell depends on the ones before it.

## Step 6 — Predict your own house price (user input)

The trained models are already in `saved_models/`, so you can do this straight away. Run the notebook again only to retrain.

### Option A — From the terminal (recommended)
```powershell
venv\Scripts\activate
python predict.py
```
(or double-click **`predict.bat`**). The program asks one question at a time:

| Prompt | Example answer |
|---|---|
| City | `lahore` or `LAHORE` (case does not matter) |
| Location / society | `dha defence` (popular locations are listed for you) |
| Property type | `house`, `flat`, `upper portion` … |
| Purpose | `sale` or `rent` |
| Area size | `10` |
| Area unit | `marla`, `kanal`, `sq ft`, `sq yd` |
| Bedrooms / bathrooms | `4` / `5` (press Enter if unknown) |
| Target year | `2026`, `2028`, `2030` … |

It prints the predicted price for your year, a likely range and a year-by-year table from 2026, then asks
**Predict another property? (yes / no)**. Small spelling mistakes are corrected (`lahor` → `lahore`).
No need to re-run the notebook for new predictions.

### Option B — Inside the notebook
Run the cell in **Section 14.7**. In VS Code the input box appears **at the top of the window**.

To change the yearly growth rate, edit `ANNUAL_GROWTH_RATE` in **Section 0.2** and run the notebook again.

---

## Common problems

| Problem | Fix |
|---|---|
| `'python' is not recognized` | Reinstall Python and tick **Add python.exe to PATH** |
| `FileNotFoundError: data/zameen-updated.csv` | The CSV is missing or wrongly named — see Step 3 |
| `ModuleNotFoundError: No module named 'torch'` | The notebook is using the wrong kernel — select **venv** (Step 5B, point 4) or run setup again |
| `ImportError: cannot import name 'TargetEncoder'` | Old scikit-learn: run `pip install -U scikit-learn` inside the venv |
| `No space left on device` | Free at least 3 GB on C: (empty Recycle Bin, Disk Cleanup), then run `pip install --no-cache-dir -r requirements.txt` |
| `Dataset fell below 1 lac records` | Your CSV is incomplete — download it again |
| `metadata.joblib not found` | Run the notebook completely once (Run All) before `predict.py` |
| Interactive cell does nothing in VS Code | Look at the **top of the VS Code window**: the input box appears there |
| Very slow / laptop freezes | Close other programs; the notebook needs about 4 GB RAM |

## For the viva
Before the viva, run the full notebook once on the real dataset and **write your own numbers** (R², RMSE, MAE, accuracy, F1, best model) into your report. Section 16 of the notebook lists likely viva questions with short answers.
