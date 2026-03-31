# 🏠 House Price Prediction

A beginner-friendly machine learning project that predicts house prices using three regression algorithms — **Linear Regression**, **Random Forest**, and **Gradient Boosting** — and automatically selects the best-performing model.

---

## 📁 Project Structure

```
house-price-prediction/
│
├── app.py                    # Main entry point
├── house_price_model.py      # ML module (training, evaluation, prediction)
├── house_price_dataset.csv   # Dataset (50 sample records)
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/your-username/house-price-prediction.git
cd house-price-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline (train + predict)
```bash
python app.py
```

### 4. Skip training — use a saved model
```bash
python app.py --predict-only
```

### 5. Interactive prediction (enter your own house details)
```bash
python app.py --interactive
```

---

## 📊 Dataset Features

| Feature         | Description                        |
|-----------------|------------------------------------|
| `area_sqft`     | Total area of the house (sq ft)    |
| `bedrooms`      | Number of bedrooms                 |
| `bathrooms`     | Number of bathrooms                |
| `floors`        | Number of floors                   |
| `age_years`     | Age of the house in years          |
| `garage`        | Number of garage spaces (0–3)      |
| `location_score`| Neighbourhood quality score (1–10) |
| `price`         | **Target** — Sale price in USD     |

---

## 🤖 Models Used

| Model                | Type           | Notes                              |
|----------------------|----------------|------------------------------------|
| Linear Regression    | Parametric     | Fast, interpretable baseline       |
| Random Forest        | Ensemble/Trees | Handles non-linearity well         |
| Gradient Boosting    | Ensemble/Trees | Often best accuracy; slower train  |

The best model is selected automatically based on **R² score** on the test set and saved to `saved_model.pkl`.

---

## 📈 Sample Output

```
🔄 Training and evaluating models...

  Linear Regression         → MAE: $18,500  RMSE: $23,100  R²: 0.9712
  Random Forest             → MAE: $11,200  RMSE: $15,400  R²: 0.9881
  Gradient Boosting         → MAE: $10,800  RMSE: $14,900  R²: 0.9893

🏆 Best model: Gradient Boosting (R² = 0.9893)

🔍 Feature Importances:
   area_sqft        ████████████████ 0.4021
   location_score   ████████████ 0.2934
   age_years        ██████ 0.1312
   ...

💰 Predicted Price : $291,450.00
```

---

## 🛠️ Requirements

- Python 3.8+
- scikit-learn
- pandas
- numpy
- joblib

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 💡 How It Works

1. **Load** the CSV dataset
2. **Preprocess** — drop nulls, split train/test (80/20), scale features with `StandardScaler`
3. **Train** all three models on the training set
4. **Evaluate** using MAE, RMSE, and R² on the test set
5. **Select** the best model automatically
6. **Save** the model and scaler with `joblib`
7. **Predict** on new house inputs

---

## 🔧 Extending the Project

- **Add more features** — add columns to the CSV and update `FEATURES` in `house_price_model.py`
- **Tune hyperparameters** — adjust `n_estimators`, `max_depth`, etc. inside `get_models()`
- **Use a real dataset** — replace the CSV with data from [Kaggle House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Add a web UI** — wrap `predict_price()` in a Flask or Streamlit app

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙌 Acknowledgements

Built with [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/), and [numpy](https://numpy.org/).
