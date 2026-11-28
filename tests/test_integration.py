
import unittest
import math
from datetime import date, timedelta

import requests


BASE_URL = "http://127.0.0.1:8000"


class StockSenseIntegrationTests(unittest.TestCase):

    def get(self, endpoint):

        return requests.get(
            BASE_URL + endpoint,
            timeout=30
        )

    def post(self, endpoint, payload):

        return requests.post(
            BASE_URL + endpoint,
            json=payload,
            timeout=120
        )

    def forecast_payload(self, **changes):

        payload = {
            "store": 1,
            "item": 1,
            "horizon": 7,
            "model_name": "Random Forest"
        }

        payload.update(changes)

        return payload

    def inventory_payload(self, **changes):

        payload = {
            "store": 1,
            "item": 1,
            "horizon": 7,
            "model_name": "Random Forest",
            "current_inventory": 60,
            "pending_orders": 10,
            "lead_time": 7,
            "service_level": 0.95
        }

        payload.update(changes)

        return payload

    def validate_forecast(self, result, horizon):

        forecast = result["forecast"]

        self.assertEqual(
            len(forecast), horizon
        )

        for index, row in enumerate(forecast):

            demand = row["predicted_demand"]

            self.assertTrue(
                math.isfinite(demand)
            )

            self.assertGreaterEqual(
                demand, 0
            )

            expected_date = (
                date(2018, 1, 1)
                + timedelta(days=index)
            )

            self.assertEqual(
                row["date"],
                expected_date.isoformat()
            )

        total = sum(
            row["predicted_demand"]
            for row in forecast
        )

        self.assertAlmostEqual(
            result["total_forecast_demand"],
            total,
            places=2
        )

    # TEST 1: Backend health
    def test_01_health(self):

        response = self.get("/health")

        self.assertEqual(
            response.status_code, 200
        )

        self.assertEqual(
            response.json()["status"],
            "healthy"
        )

    # TEST 2: Dataset metadata
    def test_02_metadata(self):

        response = self.get("/metadata")

        self.assertEqual(
            response.status_code, 200
        )

        data = response.json()

        self.assertEqual(
            data["total_records"], 913000
        )

        self.assertEqual(
            len(data["stores"]), 10
        )

        self.assertEqual(
            len(data["items"]), 50
        )

    # TEST 3: Random Forest forecast
    def test_03_random_forest(self):

        response = self.post(
            "/forecast",
            self.forecast_payload()
        )

        self.assertEqual(
            response.status_code, 200
        )

        result = response.json()

        self.validate_forecast(result, 7)

        self.assertAlmostEqual(
            result["total_forecast_demand"],
            124.71,
            places=2
        )

    # TEST 4: LSTM forecast
    def test_04_lstm(self):

        response = self.post(
            "/forecast",
            self.forecast_payload(
                model_name="LSTM"
            )
        )

        self.assertEqual(
            response.status_code, 200
        )

        self.validate_forecast(
            response.json(), 7
        )

    # TEST 5: Different store and item
    def test_05_different_product(self):

        response = self.post(
            "/forecast",
            self.forecast_payload(
                store=5,
                item=25,
                horizon=14
            )
        )

        self.assertEqual(
            response.status_code, 200
        )

        self.validate_forecast(
            response.json(), 14
        )

    # TEST 6: Maximum forecast horizon
    def test_06_long_forecast(self):

        response = self.post(
            "/forecast",
            self.forecast_payload(
                horizon=90
            )
        )

        self.assertEqual(
            response.status_code, 200
        )

        self.validate_forecast(
            response.json(), 90
        )

    # TEST 7: Inventory baseline
    def test_07_inventory(self):

        response = self.post(
            "/inventory",
            self.inventory_payload()
        )

        self.assertEqual(
            response.status_code, 200
        )

        data = response.json()

        self.assertEqual(
            data["recommended_order"], 78
        )

        self.assertEqual(
            data["reorder_point"], 148
        )

        self.assertEqual(
            data["safety_stock"], 23
        )

        self.assertEqual(
            data["stockout_risk"], "High"
        )

    # TEST 8: Excess inventory
    def test_08_overstock(self):

        response = self.post(
            "/inventory",
            self.inventory_payload(
                current_inventory=1000,
                pending_orders=0
            )
        )

        self.assertEqual(
            response.status_code, 200
        )

        data = response.json()

        self.assertEqual(
            data["recommended_order"], 0
        )

        self.assertEqual(
            data["overstock_risk"], "High"
        )

    # TEST 9: Zero inventory
    def test_09_zero_inventory(self):

        response = self.post(
            "/inventory",
            self.inventory_payload(
                current_inventory=0,
                pending_orders=0
            )
        )

        self.assertEqual(
            response.status_code, 200
        )

        data = response.json()

        self.assertEqual(
            data["recommended_order"],
            data["reorder_point"]
        )

    # TEST 10: Pending purchase orders
    def test_10_pending_orders(self):

        response = self.post(
            "/inventory",
            self.inventory_payload(
                pending_orders=100
            )
        )

        self.assertEqual(
            response.status_code, 200
        )

        self.assertEqual(
            response.json()["recommended_order"],
            0
        )

    # TEST 11: Invalid forecast horizon
    def test_11_invalid_horizon(self):

        response = self.post(
            "/forecast",
            self.forecast_payload(
                horizon=-7
            )
        )

        self.assertEqual(
            response.status_code, 422
        )

    # TEST 12: Invalid store
    def test_12_invalid_store(self):

        response = self.post(
            "/forecast",
            self.forecast_payload(
                store=999
            )
        )

        self.assertEqual(
            response.status_code, 400
        )

    # TEST 13: Negative inventory
    def test_13_negative_inventory(self):

        response = self.post(
            "/inventory",
            self.inventory_payload(
                current_inventory=-50
            )
        )

        self.assertEqual(
            response.status_code, 422
        )

    # TEST 14: Unsupported model
    def test_14_invalid_model(self):

        response = self.post(
            "/forecast",
            self.forecast_payload(
                model_name="Unknown"
            )
        )

        self.assertEqual(
            response.status_code, 422
        )

    # TEST 15: Lead time exceeds horizon
    def test_15_extended_lead_time(self):

        response = self.post(
            "/inventory",
            self.inventory_payload(
                horizon=7,
                lead_time=14
            )
        )

        self.assertEqual(
            response.status_code, 200
        )

        data = response.json()

        self.assertEqual(
            len(data["forecast"]), 7
        )

        self.assertGreaterEqual(
            data["lead_time_demand"],
            data["total_forecast_demand"]
        )

        self.assertEqual(
            data["reorder_point"],
            math.ceil(
                data["lead_time_demand"]
                + data["safety_stock"]
            )
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
