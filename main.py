from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
from utils.predict import (
    get_rice_info, predict_rice_image, predict_disease_image, answer_question
)
from groq import Groq
import os
from dotenv import load_dotenv
load_dotenv()  # This reads your .env file and sets the environment variables



app = FastAPI(title="🌾 Rice Classification & Disease Detection App")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")



# Sidebar-driven navigation
@app.get("/", response_class=HTMLResponse)
async def rice_info_page(request: Request):
    rice_varieties = {
    "Arborio": {"info": "Arborio rice is a short-grain, Italian rice variety, known for its creamy texture when cooked, particularly in dishes like risotto, and is named after the town of Arborio in the Piedmont region of Italy. Used in risottos, rich in carbohydrates, and good for digestion.", "image": "static/imgs/Arborio (51).jpg"},
    "Basmati": {"info": "Basmati is a type of long, slender-grained, aromatic rice originating from the Indian subcontinent, known for its distinct flavor, aroma, and fluffy texture when cooked. Aromatic, low in glycemic index, beneficial for diabetes control.", "image": "static/imgs/basmati (8).jpg"},
    "Ipsala": {"info": "Ipsala Rice is grown in the Ipsala Plain, one of the most fertile rice fields in Turkey. This type of rice is known for its large grains and flavor. It is especially preferred for making pilaf and stands out with its ability to remain grainy during cooking. Rich in fiber, helps in digestion and maintains gut health.", "image": "static/imgs/Ipsala (18).jpg"},
    "Jasmine": {"info": "Phytonutrients help protect your body's cells, improving your immune system and overall health. Jasmine rice is packed with folic acid. Folic acid has been linked to promoting healthy pregnancies, especially when taken before pregnancy and within the first trimester. Fragrant rice, rich in antioxidants, and provides energy.", "image": "static/imgs/Jasmine (19).jpg"},
    "Karacadag": {"info": "Karacadag rice is a rare and traditional rice variety grown in the Karacadag region of southeastern Turkey. It is highly prized for its rich flavor, firm texture, and excellent absorption properties, making it ideal for pilafs and traditional Turkish dishes. Traditional rice, boosts immunity and high in minerals.", "image": "static/imgs/Karacadag (19).jpg"},
}

    rice_diseases = {
    "Bacterial Leaf Blight": {"info": "Bacterial Leaf Blight is a serious disease affecting rice crops, caused by the bacterium Xanthomonas oryzae pv. oryzae. It leads to yellowing and wilting of leaves, significantly reducing yield and quality of the rice.", "image": "static/imgs/DSC_0365.JPG"},
    "Brown Spot": {"info": "Brown Spot is a fungal disease of rice caused by the fungus Bipolaris oryzae. It manifests as brown lesions on leaves and grains, leading to reduced photosynthesis and grain quality, ultimately impacting crop yield.", "image": "static/imgs/DSC_0104.jpg"},
    "Leaf Smut": {"info": "Leaf Smut is a fungal disease in rice caused by the fungus Entyloma oryzae. It results in blackish smutty lesions on leaves, which can coalesce and cause significant damage to the foliage, affecting the overall health and productivity of the rice plant.", "image": "static/imgs/DSC_0309.JPG"},
}

    return templates.TemplateResponse(
        "info.html",
        {"request": request, "rice_info": rice_varieties, "rice_diseases": rice_diseases, "active": "info"}
    )

@app.get("/classification", response_class=HTMLResponse)
async def classification_page(request: Request):
    return templates.TemplateResponse("classification.html", {"request": request, "active": "classification"})

@app.post("/classification/predict")
async def classification_predict(file: UploadFile = File(...)):
    contents = await file.read()
    result = predict_rice_image(contents)
    print("✅ Model Prediction Result:", result)  # 👈 Add this line
    return JSONResponse(result)


@app.get("/disease", response_class=HTMLResponse)
async def disease_page(request: Request):
    return templates.TemplateResponse("disease.html", {"request": request})

@app.post("/disease/predict")
async def disease_predict(file: UploadFile = File(...)):
    try:
        # Read image bytes
        image_bytes = await file.read()

        # Call the predict function
        prediction_result = predict_disease_image(image_bytes)

        return JSONResponse(content=prediction_result)
    except Exception as e:
        return JSONResponse(
            status_code=500, content={"error": f"Prediction failed: {str(e)}"}
        )

@app.get("/chatbot", response_class=HTMLResponse)
async def chatbot_page(request: Request):
    return templates.TemplateResponse("chatbot.html", {"request": request, "active": "chatbot"})

@app.post("/chatbot/ask")
async def chatbot_ask(request: Request):
    data = await request.json()  # Correct way in FastAPI
    question = data.get("question", "").strip()

    if not question:
        return JSONResponse({"answer": "Please ask a valid question."})

    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

    client = Groq(api_key=GROQ_API_KEY)

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": f"Answer this rice-related question clearly: {question}"}],
            max_tokens=2048
        )

        # Make sure to get proper text
        answer = response.choices[0].message.content

        # Ensure spaces exist in error messages
        if not answer.strip():
            answer = "❌ Received empty response from Groq."

        return JSONResponse({"answer": answer})

    except Exception as e:
        # Proper spacing and readability
        print("Groq API error:", e)
        return JSONResponse({"answer": f"❌ Error fetching response from Groq: {str(e)}"})




if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
