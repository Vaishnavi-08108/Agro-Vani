""" import requests
import os
from dotenv import load_dotenv

load_dotenv()

def translate_to_kannada(text):
    # Bhashini uses a specialized 'Inference' endpoint
    url = "https://dhruva_api.bhashini.gov.in/services/inference/pipeline"
    
    headers = {
        "Authorization": os.getenv("BHASHINI_API_KEY"),
        "Content-Type": "application/json"
    }
    
    payload = {
        "pipelineTasks": [
            {
                "taskType": "translation",
                "config": {
                    "language": {
                        "sourceLanguage": "en",
                        "targetLanguage": "kn" # 'kn' is for Kannada
                    }
                }
            }
        ],
        "inputData": {
            "input": [{"source": text}]
        }
    }
    
    response = requests.post(url, json=payload, headers=headers)
    # This will return the translated text from the Bhashini model
    return response.json()['pipelineResponse'][0]['output'][0]['target'] """

import os
from google.cloud import translate_v2 as translate # You'll need: pip install google-cloud-translate

def translate_text(text, target_lang='kn'):
    # TODO: Switch to Bhashini logic once API key is approved in 2 months
    
    # Current Google Logic
    translate_client = translate.Client(api_key=os.getenv("GOOGLE_TRANSLATE_API_KEY"))
    result = translate_client.translate(text, target_language=target_lang)
    return result['translatedText']