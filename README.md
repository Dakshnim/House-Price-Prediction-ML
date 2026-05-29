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
├── train.py                # Train and save the model
├── house_price_model.pkl   # Saved model (generated)
├── train.csv               # Training data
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

   This creates `house_price_model.pkl` and prints MAE and R² on the test split.

5. **Run the web app**

   ```bash
   python app.py
   ```

6. Open **http://127.0.0.1:5000** in your browser, enter area, bedrooms, and bathrooms, then click **Predict Price**.

## How it works

1. `train.py` loads `train.csv`, trains a Linear Regression model on the three features, evaluates on a 20% holdout set, and saves the model with pickle.
2. `app.py` loads `house_price_model.pkl` at startup and uses it to predict prices from form submissions.
3. The frontend (`templates/index.html` + `static/style.css`) provides a responsive card-based UI with a light professional theme.

## Tech stack

- Python, pandas, scikit-learn, pickle
- Flask
- HTML & CSS
