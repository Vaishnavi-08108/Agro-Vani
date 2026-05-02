# services/price_service.py
import requests
import os
from dotenv import load_dotenv

load_dotenv()

# India's government open data API for mandi (market) prices
# Register free at: https://data.gov.in → get your API key
AGMARKNET_URL = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
API_KEY = os.getenv("AGMARKNET_API_KEY")


def get_crop_prices(crop_name: str, state: str = None, limit: int = 20) -> list:
    """
    Fetches real-time mandi prices for a crop from data.gov.in
    ELI5: Like checking today's newspaper for vegetable prices,
    but automated and filtered for your area.
    """
    params = {
        "api-key" : API_KEY,
        "format"  : "json",
        "limit"   : limit,
        "filters[commodity]": crop_name.capitalize(),
    }

    if state:
        params["filters[state]"] = state

    try:
        response = requests.get(AGMARKNET_URL, params=params, timeout=10)
        data     = response.json()

        if "records" not in data:
            return []

        # Clean and sort by best price
        prices = []
        for record in data["records"]:
            prices.append({
                "market"   : record.get("market", "Unknown"),
                "district" : record.get("district", ""),
                "state"    : record.get("state", ""),
                "crop"     : record.get("commodity", crop_name),
                "variety"  : record.get("variety", "General"),
                "min_price": float(record.get("min_price", 0)),
                "max_price": float(record.get("max_price", 0)),
                "modal_price": float(record.get("modal_price", 0)),  # most common price
                "date"     : record.get("arrival_date", ""),
            })

        # Sort by best (highest modal) price — farmer wants to sell at best rate
        prices.sort(key=lambda x: x["modal_price"], reverse=True)
        return prices

    except Exception as e:
        print(f"Price API error: {e}")
        return []


def get_best_market(crop_name: str, state: str) -> dict:
    """Returns the single best market for a given crop and state."""
    prices = get_crop_prices(crop_name, state, limit=50)
    if not prices:
        return {"error": "No price data found for this crop"}
    return prices[0]   # already sorted by best price