# routes/prices.py
from fastapi import APIRouter, Query
from services.price_service import get_crop_prices, get_best_market

router = APIRouter()


@router.get("/prices")
async def crop_prices(
    crop    : str           = Query(..., description="Crop name e.g. Tomato"),
    state   : str           = Query(None, description="State name e.g. Maharashtra"),
    limit   : int           = Query(10,  description="Max results")
):
    """
    Endpoint: GET /prices?crop=Tomato&state=Maharashtra
    Returns sorted list of mandi prices — best price first.

    ELI5: Farmer asks 'Where should I sell my tomatoes today?'
    This checks all nearby markets and ranks them by price.
    """
    prices = get_crop_prices(crop, state, limit)

    if not prices:
        return {
            "success": False,
            "message": f"No price data found for {crop}",
            "prices" : []
        }

    return {
        "success"   : True,
        "crop"      : crop,
        "state"     : state,
        "best_market": prices[0]["market"],
        "best_price" : prices[0]["modal_price"],
        "prices"    : prices
    }


@router.get("/prices/best")
async def best_market(
    crop : str = Query(...),
    state: str = Query(...)
):
    """
    Endpoint: GET /prices/best?crop=Onion&state=Karnataka
    Returns ONLY the single best market to sell at today.
    """
    best = get_best_market(crop, state)
    return {"success": True, "recommendation": best}