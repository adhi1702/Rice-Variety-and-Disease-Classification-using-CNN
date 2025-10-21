import numpy as np
import tensorflow as tf
from PIL import Image
import io, os
from groq import Groq

# Load models once
rice_model = tf.keras.models.load_model("models/rice_classifier.h5", compile=False)
disease_model = tf.keras.models.load_model("models/rice_disease_model.h5", compile=False)

rice_varieties = {
    "Arborio": {"info": "Arborio rice is a short-grain, Italian rice variety, known for its creamy texture when cooked, particularly in dishes like risotto, and is named after the town of Arborio in the Piedmont region of Italy. Used in risottos, rich in carbohydrates, and good for digestion.", "image": "static/imgs/Arborio (51).jpg"},
    "Basmati": {"info": "Basmati is a type of long, slender-grained, aromatic rice originating from the Indian subcontinent, known for its distinct flavor, aroma, and fluffy texture when cooked. Aromatic, low in glycemic index, beneficial for diabetes control.", "image": "static/imgs/basmati (8).jpg"},
    "Ipsala": {"info": "Ipsala Rice is grown in the Ipsala Plain, one of the most fertile rice fields in Turkey. This type of rice is known for its large grains and flavor. It is especially preferred for making pilaf and stands out with its ability to remain grainy during cooking. Rich in fiber, helps in digestion and maintains gut health.", "image": "static/imgs/Ipsala (18).jpg"},
    "Jasmine": {"info": "Phytonutrients help protect your body's cells, improving your immune system and overall health. Jasmine rice is packed with folic acid. Folic acid has been linked to promoting healthy pregnancies, especially when taken before pregnancy and within the first trimester. Fragrant rice, rich in antioxidants, and provides energy.", "image": "static/imgs/Jasmine (19).jpg"},
    "Karacadag": {"info": "Karacadag rice is a rare and traditional rice variety grown in the Karacadag region of southeastern Turkey. It is highly prized for its rich flavor, firm texture, and excellent absorption properties, making it ideal for pilafs and traditional Turkish dishes. Traditional rice, boosts immunity and high in minerals.", "image": "static/imgs/Karacadag (19).jpg"},
}

rice_diseases = {
    "Bacterial Leaf Blight": "Bacterial Leaf Blight is a serious disease affecting rice crops, caused by the bacterium Xanthomonas oryzae pv. oryzae. It leads to yellowing and wilting of leaves, significantly reducing yield and quality of the rice.",
    "Brown Spot": "Brown Spot is a fungal disease of rice caused by the fungus Bipolaris oryzae. It manifests as brown lesions on leaves and grains, leading to reduced photosynthesis and grain quality, ultimately impacting crop yield.",
    "Leaf Smut": "Leaf Smut is a fungal disease in rice caused by the fungus Entyloma oryzae. It results in blackish smutty lesions on leaves, which can coalesce and cause significant damage to the foliage, affecting the overall health and productivity of the rice plant."
}

def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((128,128))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

def get_rice_info():
    # Render same info as Streamlit page
    return rice_varieties

def get_disease_info():
    return rice_diseases

def predict_rice_image(image_bytes):
    x = preprocess_image(image_bytes)
    preds = rice_model.predict(x)[0]
    idx = int(np.argmax(preds))
    class_name = list(rice_varieties.keys())[idx]
    return {
        "prediction": class_name,
        "confidence": float(preds[idx]),
        "info": rice_varieties[class_name]["info"]
    }

def predict_disease_image(image_bytes):
    x = preprocess_image(image_bytes)
    preds = disease_model.predict(x)[0]
    idx = int(np.argmax(preds))
    class_name = list(rice_diseases.keys())[idx]
    return {
        "prediction": class_name,
        "confidence": float(preds[idx]),
        "info": rice_diseases[class_name]
    }

def answer_question(question: str):
    api_key = os.getenv("GROQ_API_KEY", "YOUR_API_KEY")
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": question}],
        max_tokens=512
    )
    return response.choices[0].message.content
