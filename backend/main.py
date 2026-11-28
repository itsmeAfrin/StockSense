
import logging
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.prediction_engine import (
    forecast_demand,
    load_data
)

from src.inventory_engine import plan_inventory


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Initialize FastAPI application
app = FastAPI(
    title="StockSense API",
    description=(
        "Retail Demand Forecasting and "
        "Inventory Replenishment Planning "
        "using Machine Learning and Deep Learning"
    ),
    version="1.0.0"
)


# Supported forecasting models
ModelName = Literal[
    "Random Forest",
    "LSTM"
]


# Forecast request schema
class ForecastRequest(BaseModel):

    store: int = Field(..., ge=1)

    item: int = Field(..., ge=1)

    horizon: int = Field(
        default=7,
        ge=1,
        le=90
    )

    model_name: ModelName = "Random Forest"


# Inventory request schema
class InventoryRequest(ForecastRequest):

    current_inventory: int = Field(
        ...,
        ge=0
    )

    pending_orders: int = Field(
        default=0,
        ge=0
    )

    lead_time: int = Field(
        default=7,
        ge=1,
        le=90
    )

    service_level: float = Field(
        default=0.95,
        gt=0.50,
        lt=1.0
    )


# Home endpoint
@app.get("/", tags=["System"])
def home():

    return {
        "application": "StockSense",
        "version": "1.0.0",
        "message": "StockSense API is running",
        "documentation": "/docs"
    }


# Health check endpoint
@app.get("/health", tags=["System"])
def health_check():

    return {
        "status": "healthy"
    }


# Dataset information endpoint
@app.get("/metadata", tags=["Dataset"])
def metadata():

    df = load_data()

    return {
        "total_records": int(len(df)),
        "stores": sorted(
            df["store"].astype(int).unique().tolist()
        ),
        "items": sorted(
            df["item"].astype(int).unique().tolist()
        ),
        "start_date": str(
            df["date"].min().date()
        ),
        "end_date": str(
            df["date"].max().date()
        ),
        "models": [
            "Random Forest",
            "LSTM"
        ]
    }


# Demand forecasting endpoint
@app.post("/forecast", tags=["Forecasting"])
def forecast(request: ForecastRequest):

    try:

        result = forecast_demand(
            store=request.store,
            item=request.item,
            horizon=request.horizon,
            model_name=request.model_name
        )

        return {
            "store": request.store,
            "item": request.item,
            "model": request.model_name,
            "horizon": request.horizon,
            "total_forecast_demand": round(
                float(
                    result["predicted_demand"].sum()
                ),
                2
            ),
            "average_daily_demand": round(
                float(
                    result["predicted_demand"].mean()
                ),
                2
            ),
            "forecast": result.to_dict(
                orient="records"
            )
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.exception("Forecasting failed")

        raise HTTPException(
            status_code=500,
            detail="Forecasting failed."
        ) from error


# Inventory replenishment endpoint
@app.post("/inventory", tags=["Inventory"])
def inventory(request: InventoryRequest):

    try:

        result = plan_inventory(
            store=request.store,
            item=request.item,
            current_inventory=request.current_inventory,
            pending_orders=request.pending_orders,
            lead_time=request.lead_time,
            horizon=request.horizon,
            service_level=request.service_level,
            model_name=request.model_name
        )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.exception("Inventory planning failed")

        raise HTTPException(
            status_code=500,
            detail="Inventory planning failed."
        ) from error
