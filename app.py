from flask import Flask, request, jsonify
import numpy as np
from PIL import Image
import io, base64

app = Flask(__name__)

class EmissionsEstimator:
    def __init__(self):
        self.coefs = np.array([0.9, 0.05, -0.2])
        self.intercept = 0.1
    def predict(self, features):
        x = np.array(features, dtype=float)
        if x.size < 3:
            x = np.pad(x, (0, 3 - x.size), 'constant')
        return float(np.dot(self.coefs, x) + self.intercept)

class WasteClassifier:
    labels = ['plastic', 'paper', 'organic', 'glass', 'metal', 'other']
    def predict_image(self, img_bytes):
        img = Image.open(io.BytesIO(img_bytes)).convert('L').resize((64,64))
        arr = np.array(img)
        m = arr.mean()
        idx = int((m / 255.0) * (len(self.labels)-1))
        conf = 0.5 + (abs(128 - m) / 255.0) * 0.5
        return self.labels[idx], float(conf)

em_model = EmissionsEstimator()
waste_model = WasteClassifier()

@app.route('/predict/emissions', methods=['POST'])
def predict_emissions():
    data = request.get_json() or {}
    features = data.get('features') or data.get('feature_vector') or []
    try:
        pred = em_model.predict(features)
        return jsonify({'co2_kg': round(pred, 4), 'features_received': features})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict/waste-image', methods=['POST'])
def predict_waste_image():
    if 'image' in request.files:
        img_bytes = request.files['image'].read()
    else:
        body = request.get_json() or {}
        b64 = body.get('image_base64')
        if not b64:
            return jsonify({'error': 'No image provided'}), 400
        img_bytes = base64.b64decode(b64)
    try:
        label, conf = waste_model.predict_image(img_bytes)
        return jsonify({'label': label, 'confidence': round(conf,4)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=False)
