# main.py — KisanCare Backend Entry Point
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load .env before importing routes
load_dotenv()

from routes.disease   import router as disease_router
from routes.chatbot   import router as chatbot_router
from routes.prices    import router as prices_router
from routes.whatsapp  import router as whatsapp_router

# ── App setup ───────────────────────────────────────────
app = FastAPI(
    title       = "KisanCare API",
    description = "AI-powered farming assistant for Indian farmers",
    version     = "1.0.0"
)

# Allow Flutter app to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],   # tighten this in production
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ── Register all routes ─────────────────────────────────
app.include_router(disease_router,   prefix="/disease",   tags=["Disease Detection"])
app.include_router(chatbot_router,   prefix="/chatbot",   tags=["Chatbot"])
app.include_router(prices_router,    prefix="/market",    tags=["Market Prices"])
app.include_router(whatsapp_router,  prefix="/webhook",   tags=["WhatsApp"])


@app.get("/")
async def root():
    return {
        "app"    : "KisanCare API",
        "status" : "running",
        "routes" : ["/disease/predict", "/chatbot/chat",
                    "/market/prices",   "/webhook/whatsapp"]
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "version": "1.0.0"}