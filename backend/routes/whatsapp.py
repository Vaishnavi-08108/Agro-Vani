# routes/whatsapp.py
from fastapi import APIRouter, Request, HTTPException, Query
from services.ml_service import predict_disease
from services.translate_service import translate_text
import httpx
import os
import requests as req

router = APIRouter()

WA_TOKEN    = os.getenv("WHATSAPP_TOKEN")
WA_PHONE_ID = os.getenv("WHATSAPP_PHONE_ID")
VERIFY_TOKEN= os.getenv("WHATSAPP_VERIFY_TOKEN")


def send_whatsapp_message(to: str, text: str):
    """Sends a text reply back to the farmer on WhatsApp."""
    url = f"https://graph.facebook.com/v18.0/{WA_PHONE_ID}/messages"
    headers = {"Authorization": f"Bearer {WA_TOKEN}", "Content-Type": "application/json"}
    payload = {"messaging_product": "whatsapp", "to": to,
               "type": "text", "text": {"body": text}}
    req.post(url, json=payload, headers=headers)


@router.get("/whatsapp")
async def verify_webhook(
    hub_mode      : str = Query(None, alias="hub.mode"),
    hub_challenge : str = Query(None, alias="hub.challenge"),
    hub_verify_token: str = Query(None, alias="hub.verify_token"),
):
    """
    Meta requires this verification step when you first set up the webhook.
    ELI5: Meta knocks on your door and asks for a password.
    You confirm, and Meta starts forwarding WhatsApp messages to you.
    """
    if hub_mode == "subscribe" and hub_verify_token == VERIFY_TOKEN:
        return int(hub_challenge)
    raise HTTPException(status_code=403, detail="Verification failed")


@router.post("/whatsapp")
async def receive_message(request: Request):
    """
    Endpoint: POST /whatsapp
    Receives messages from WhatsApp, processes them, sends a reply.

    ELI5: A farmer sends 'my tomato leaves are yellow' on WhatsApp.
    This function reads that message, figures out the answer,
    and sends a reply — all automatically.
    """
    body = await request.json()

    try:
        entry   = body["entry"][0]
        changes = entry["changes"][0]["value"]
        message = changes["messages"][0]
        from_number = message["from"]
        msg_type    = message["type"]

        if msg_type == "text":
            # Text message — send to chatbot
            text = message["text"]["body"]
            reply = f"Namaste! You said: '{text}'\nFor farming advice, ask me anything about crops, diseases, or prices!"
            send_whatsapp_message(from_number, reply)

        elif msg_type == "image":
            # Image — download and run disease detection
            image_id  = message["image"]["id"]
            media_url_resp = req.get(
                f"https://graph.facebook.com/v18.0/{image_id}",
                headers={"Authorization": f"Bearer {WA_TOKEN}"}
            )
            media_url = media_url_resp.json()["url"]
            img_data  = req.get(
                media_url,
                headers={"Authorization": f"Bearer {WA_TOKEN}"}
            ).content

            # Run ML prediction
            result = predict_disease(img_data)
            reply  = (
                f"Disease detected: {result['disease']}\n"
                f"Crop: {result['crop']}\n"
                f"Confidence: {result['confidence']}%\n"
                f"Treatment: {result['treatment']}"
            )
            send_whatsapp_message(from_number, reply)

    except (KeyError, IndexError):
        # Ignore non-message events (status updates, etc.)
        pass

    # WhatsApp requires a 200 OK response immediately
    return {"status": "ok"}