# routes/disease.py
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from services.ml_service import predict_disease
from services.translate_service import translate_text

router = APIRouter()


@router.post("/predict")
async def predict(
    file    : UploadFile = File(...),    # the leaf image
    language: str        = Form("english")  # farmer's preferred language
):
    """
    Endpoint: POST /disease/predict
    Receives a leaf image → returns disease name + treatment in farmer's language.

    ELI5: The farmer takes a photo of their sick plant.
    This endpoint is like handing that photo to our AI doctor.
    The doctor examines it and replies in the farmer's own language.
    """

    # Only accept image files
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file")

    # File size limit — 10MB
    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large. Max 10MB.")

    # Run ML prediction
    result = predict_disease(contents)

    # Translate results to farmer's language
    if language.lower() != "english":
        result["disease"]   = translate_text(result["disease"],   language)
        result["treatment"] = translate_text(result["treatment"],  language)
        result["crop"]      = translate_text(result["crop"],       language)

    return {
        "success" : True,
        "language": language,
        **result
    }