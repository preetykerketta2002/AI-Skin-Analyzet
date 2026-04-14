from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)
CORS(app)

model = load_model("skin_analyzer_model.h5")

classes = ["acne","blackheads","dark_spots","pores","wrinkles","normal_skin"]

recommendations = {
    "acne":"Use salicylic acid cleanser and benzoyl peroxide treatment.",
    "blackheads":"Use salicylic acid exfoliant and clay mask weekly.",
    "dark_spots":"Use vitamin C serum and sunscreen daily.",
    "pores":"Use niacinamide serum and clay mask.",
    "wrinkles":"Use retinol and hydrating moisturizer."
}

routine = {
    "acne":{
        "morning":["Gentle cleanser","Oil-free moisturizer","Sunscreen"],
        "night":["Salicylic acid cleanser","Benzoyl peroxide","Light moisturizer"]
    },
    "blackheads":{
        "morning":["Cleanser","Niacinamide serum","Sunscreen"],
        "night":["Salicylic acid exfoliant","Moisturizer"]
    },
    "dark_spots":{
        "morning":["Vitamin C serum","Moisturizer","Sunscreen"],
        "night":["Niacinamide serum","Hydrating moisturizer"]
    },
    "pores":{
        "morning":["Cleanser","Niacinamide serum","Sunscreen"],
        "night":["Clay mask","Moisturizer"]
    },
    "wrinkles":{
        "morning":["Vitamin C serum","Moisturizer","Sunscreen"],
        "night":["Retinol","Hyaluronic acid moisturizer"]
    }
}

def preprocess(img):
    img = img.resize((224,224))
    img = np.array(img)/255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    img = Image.open(file)

    processed = preprocess(img)
    pred = model.predict(processed)[0]

    class_index = np.argmax(pred)
    predicted_class = classes[class_index]
    confidence = float(pred[class_index])

    severity = "Severe" if confidence > 0.9 else "Moderate"

    if predicted_class == "normal_skin":
        return jsonify({
            "condition": "Healthy Skin",
            "confidence": confidence,
            "severity": "None",
            "treatment": "Basic skincare is sufficient",
            "morning": ["Gentle cleanser","Moisturizer","Sunscreen"],
            "night": ["Cleanser","Moisturizer"]
        })

    return jsonify({
        "condition": predicted_class,
        "confidence": confidence,
        "severity": severity,
        "treatment": recommendations[predicted_class],
        "morning": routine[predicted_class]["morning"],
        "night": routine[predicted_class]["night"]
    })

if __name__ == "__main__":
    app.run(debug=True)