
import math
from statistics import NormalDist

import numpy as np

try:
    from .prediction_engine import (
        forecast_demand,
        get_history
    )
except ImportError:
    from prediction_engine import (
        forecast_demand,
        get_history
    )


def plan_inventory(
    store,
    item,
    current_inventory,
    pending_orders=0,
    lead_time=7,
    horizon=7,
    service_level=0.95,
    model_name="Random Forest"
):

    # Validate inventory inputs
    for name, value in [
        ("Current inventory", current_inventory),
        ("Pending orders", pending_orders)
    ]:
        if (
            not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                f"{name} must be non-negative."
            )

    for name, value in [
        ("Lead time", lead_time),
        ("Horizon", horizon)
    ]:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= 90
        ):
            raise ValueError(
                f"{name} must be an integer "
                "between 1 and 90."
            )

    if not 0.50 < service_level < 1:
        raise ValueError(
            "Service level must be between "
            "0.50 and 1, excluding endpoints."
        )

    # Forecast enough days for lead time
    forecast_days = max(
        horizon, lead_time
    )

    forecast = forecast_demand(
        store=store,
        item=item,
        horizon=forecast_days,
        model_name=model_name
    )

    demand = forecast[
        "predicted_demand"
    ].to_numpy()

    total_demand = float(
        demand[:horizon].sum()
    )

    lead_time_demand = float(
        demand[:lead_time].sum()
    )

    average_demand = float(
        demand[:horizon].mean()
    )

    # Historical demand variability
    history = get_history(store, item)

    recent_sales = history[
        "sales"
    ].tail(28).to_numpy(dtype=float)

    demand_std = float(
        np.std(recent_sales, ddof=1)
    )

    # Safety stock calculation
    z_score = NormalDist().inv_cdf(
        service_level
    )

    safety_stock = math.ceil(
        z_score
        * demand_std
        * math.sqrt(lead_time)
    )

    reorder_point = math.ceil(
        lead_time_demand + safety_stock
    )

    inventory_position = (
        current_inventory + pending_orders
    )

    recommended_order = math.ceil(
        max(
            0,
            reorder_point - inventory_position
        )
    )

    # Rule-based stockout risk
    if inventory_position < lead_time_demand:

        stockout_risk = "High"

    elif (
        current_inventory < lead_time_demand
        or inventory_position < reorder_point
    ):

        stockout_risk = "Medium"

    else:

        stockout_risk = "Low"

    # Rule-based overstock indicator
    if inventory_position > 2 * reorder_point:

        overstock_risk = "High"

    elif inventory_position > 1.5 * reorder_point:

        overstock_risk = "Medium"

    else:

        overstock_risk = "Low"

    # Generate business recommendation
    if recommended_order > 0:

        recommendation = (
            f"Order {recommended_order} units "
            "to restore the target inventory position."
        )

    elif overstock_risk == "High":

        recommendation = (
            "Avoid additional orders and review "
            "excess inventory."
        )

    else:

        recommendation = (
            "No additional order required. "
            "Continue monitoring demand."
        )

    if current_inventory < lead_time_demand:

        recommendation += (
            " Review incoming delivery dates "
            "for possible stock shortages."
        )

    return {
        "store": int(store),
        "item": int(item),
        "model": model_name,
        "forecast_horizon": horizon,
        "lead_time": lead_time,
        "service_level": service_level,
        "current_inventory": current_inventory,
        "pending_orders": pending_orders,
        "inventory_position": inventory_position,
        "total_forecast_demand": round(
            total_demand, 2
        ),
        "average_daily_demand": round(
            average_demand, 2
        ),
        "lead_time_demand": round(
            lead_time_demand, 2
        ),
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
        "recommended_order": recommended_order,
        "stockout_risk": stockout_risk,
        "overstock_risk": overstock_risk,
        "recommendation": recommendation,
        "forecast": forecast.head(
            horizon
        ).to_dict(orient="records")
    }


# Test inventory planning
if __name__ == "__main__":

    result = plan_inventory(
        store=1,
        item=1,
        current_inventory=60,
        pending_orders=10,
        lead_time=7,
        horizon=7,
        service_level=0.95,
        model_name="Random Forest"
    )

    print("\nSTOCKSENSE INVENTORY PLANNER")
    print("=" * 45)

    for key, value in result.items():

        if key != "forecast":
            print(f"{key}: {value}")

    print("\nDaily forecast:")

    for row in result["forecast"]:
        print(row)

    print("\nInventory engine test completed!")
