import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model# type: ignore
from tensorflow.keras.preprocessing import image# type: ignore
from color_utils import get_dominant_color, color_name

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = load_model("model.keras")

# ⚠️ MUST MATCH train_data.class_indices ORDER
class_names = ['checked', 'floral', 'graphic', 'stripe', 'zigzag']

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    img_path = None

    if request.method == "POST":
        file = request.files["image"]
        img_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(img_path)

        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        preds = model.predict(img_array)[0]

        top3 = sorted(
            zip(class_names, preds),
            key=lambda x: x[1],
            reverse=True
        )[:1]

        rgb = get_dominant_color(img_path)
        color = color_name(rgb)

        result = {
            "top3": top3,
            "color": color,
            "rgb": rgb
        }

    return render_template("index.html", result=result, img_path=img_path)

if __name__ == "__main__":
    app.run(debug=True)
