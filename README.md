# House Price Prediction

A Flask web application that predicts house sale prices using **Linear Regression** trained on the [Kaggle House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) dataset.

## Features used

| Input (UI)        | Dataset column  |
|-------------------|-----------------|
| Area (sq ft)      | `GrLivArea`     |
| Number of Bedrooms| `BedroomAbvGr`  |
| Number of Bathrooms | `FullBath`    |

**Target:** `SalePrice`

## Project structure

```
HousePricePrediction/
│
├── app.py                  # Flask web server
├── train.py                # Train, log to MLflow, and save the model
├── house_price_model.pkl   # Saved model (generated)
├── train.csv               # Training data
├── Dockerfile              # Container image definition
├── .dockerignore           # Docker build exclusions
├── templates/
│   └── index.html          # Web UI
├── static/
│   └── style.css           # Styles
├── requirements.txt
└── README.md
```

## Setup

1. **Create a virtual environment (recommended)**

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Place `train.csv` in the project root**

   Download from the [Kaggle competition data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) if you do not already have it.

4. **Train the model**

   ```bash
   python train.py
   ```

   This creates `house_price_model.pkl`, prints MAE and R² on the test split, and logs the run to MLflow.

5. **Run the web app**

   ```bash
   python app.py
   ```

6. Open **http://127.0.0.1:5000** in your browser, enter area, bedrooms, and bathrooms, then click **Predict Price**.

## MLflow experiment tracking

`train.py` logs each training run to the local MLflow tracking server under the experiment **`house-price-prediction`**.

### Logged parameters

| Parameter | Value |
|-----------|-------|
| `model_type` | `LinearRegression` |
| `test_size` | `0.2` |
| `random_state` | `42` |
| `features` | `GrLivArea,BedroomAbvGr,FullBath` |
| `target` | `SalePrice` |
| `n_train_samples` | training set size |
| `n_test_samples` | test set size |

### Logged metrics

- `rmse` — Root Mean Squared Error on the test set
- `mae` — Mean Absolute Error on the test set
- `r2` — R² score on the test set

The trained scikit-learn model is also logged as an MLflow artifact.

### View runs locally

After training, start the MLflow UI from the project root:

```bash
mlflow ui
```

Open **http://127.0.0.1:5000** (MLflow default port). If the Flask app is already using port 5000, run MLflow on another port:

```bash
mlflow ui --port 5001
```

Runs are stored in the `mlruns/` directory (created automatically).

## Docker

The Docker image trains the model during build (since `*.pkl` is excluded from the build context) and then serves the Flask app on port 5000.

### Build the image

```bash
docker build -t house-price-prediction .
```

### Run the container

```bash
docker run -p 5000:5000 house-price-prediction
```

Open **http://localhost:5000** in your browser.

### Environment variables (optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `FLASK_DEBUG` | `false` in Docker, `true` locally | Enable Flask debug mode |
| `FLASK_HOST` | `0.0.0.0` in Docker, `127.0.0.1` locally when debug is on | Bind address |
| `PORT` | `5000` | Port the app listens on |

Example with custom port:

```bash
docker run -p 8080:8080 -e PORT=8080 house-price-prediction
```

## How it works

1. `train.py` loads `train.csv`, trains a Linear Regression model on the three features, evaluates on a 20% holdout set, logs parameters/metrics/model to MLflow, and saves the model with pickle.
2. `app.py` loads `house_price_model.pkl` at startup and uses it to predict prices from form submissions.
3. The frontend (`templates/index.html` + `static/style.css`) provides a responsive card-based UI with a light professional theme.

## Tech stack

- Python, pandas, scikit-learn, pickle
- MLflow (experiment tracking)
- Flask
- Docker
- HTML & CSS
