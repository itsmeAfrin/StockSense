# StockSense

### Retail Demand Forecasting and Inventory Replenishment Planning Using Machine Learning

## Project Overview

StockSense is an end-to-end retail demand forecasting and inventory planning application that combines Machine Learning, Deep Learning, REST APIs and an interactive dashboard to support data-driven inventory decisions.

## Key Features

- Retail demand forecasting using Random Forest and LSTM
- Store-wise and product-wise predictions
- Custom forecasting horizon from 1 to 90 days
- Inventory replenishment recommendations
- Safety stock and reorder point calculation
- Lead time and pending purchase order consideration
- Stockout and overstock risk indicators
- Interactive analytics dashboard
- CSV export functionality
- REST API with Swagger documentation
- Docker-based containerization
- Automated integration testing

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Data Processing | Pandas, NumPy |
| Model Serialization | Joblib, PyTorch |
| Backend | FastAPI |
| API Server | Uvicorn |
| Frontend | Streamlit |
| Containerization | Docker, Docker Compose |
| Version Control | Git, GitHub |
| Testing | Python unittest |

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Dashboard]
    B --> C[FastAPI Backend]
    C --> D[Prediction Engine]
    D --> E[Feature Engineering]
    E --> F[Random Forest]
    E --> G[LSTM]
    F --> H[Demand Forecast]
    G --> H
    H --> I[Inventory Planning Engine]
    I --> J[Replenishment Recommendations]
    J --> B
```

## Dataset

The historical retail sales dataset contains:

- 913,000 sales records
- 10 stores
- 50 products
- 500 store-product combinations
- Historical period: 2013–2017

Dataset attributes:

- date
- store
- item
- sales

The raw dataset is not distributed in this repository. Obtain an authorized copy and place it at `data/raw/train.csv` before building the application.

## Model Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 6.9115 | 9.0321 | 0.9181 |
| Random Forest | 6.3637 | 8.3021 | 0.9308 |
| Gradient Boosting | 6.6729 | 8.7352 | 0.9234 |
| LSTM | 7.1828 | 9.4322 | 0.9106 |

Random Forest achieved the best reported historical evaluation performance.

These metrics represent historical test evaluations and do not guarantee equivalent accuracy for recursive multi-day forecasts.

## Inventory Optimization

The inventory planning engine calculates:

- Forecasted demand
- Average daily demand
- Lead time demand
- Safety stock
- Reorder point
- Inventory position
- Recommended replenishment quantity
- Stockout and overstock risk indicators

Inventory inputs are supplied by the user. Historical inventory examples use simulated inventory values.

## Project Structure

```text
StockSense/
├── backend/
│   └── main.py
├── src/
│   ├── feature_engineering.py
│   ├── random_forest_model.py
│   ├── gradient_boosting_model.py
│   ├── linear_regression_model.py
│   ├── lstm_model.py
│   ├── prediction_engine.py
│   └── inventory_engine.py
├── data/
│   ├── raw/
│   └── processed/
├── reports/
├── tests/
│   └── test_integration.py
├── .streamlit/
├── app.py
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── requirements-backend.txt
├── requirements-frontend.txt
├── requirements.txt
└── README.md
```

## Running with Docker

Prerequisites:

- Docker Desktop or Docker Engine
- Docker Compose
- Authorized historical dataset

Clone the repository:

```bash
git clone https://github.com/itsmeAfrin/StockSense.git
cd StockSense
```

Place the required dataset at `data/raw/train.csv`.

Build and start the application:

```bash
docker compose build
docker compose up -d
```

Access the services:

| Service | URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| Swagger Documentation | http://localhost:8000/docs |

Stop the application:

```bash
docker compose down
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | Backend health status |
| GET | /metadata | Dataset and model metadata |
| POST | /forecast | Demand forecasting |
| POST | /inventory | Inventory replenishment planning |

## Testing

With the backend running and Python requests installed:

```bash
python tests/test_integration.py
```

Validation results:

- Total integration tests: 15
- Passed: 15
- Failed: 0
- Dockerized test execution time: 7.645 seconds

## Deployment Status

- Local application: Completed
- Docker containerization: Completed
- Automated integration testing: Completed
- Cloud deployment: Pending

## Limitations

- Predictions depend on historical sales patterns.
- Recursive forecasts may accumulate prediction errors.
- Inventory recommendations depend on user-provided inputs.
- Risk indicators are heuristic rather than calibrated probabilities.
- Real-time ERP integration is not implemented.
- Cloud scalability has not yet been validated.

## Future Enhancements

- Real-time inventory integration
- Automated model retraining
- External demand factors and promotional data
- Database integration
- Forecast uncertainty estimation
- Enterprise authentication and monitoring

## Author

**Afrin**

GitHub: [itsmeAfrin](https://github.com/itsmeAfrin)

## Conclusion

StockSense demonstrates an end-to-end implementation of Machine Learning and Deep Learning for retail demand forecasting and inventory replenishment planning, integrating predictive analytics, API services, interactive visualization, containerization and automated testing.