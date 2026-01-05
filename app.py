"""
Flask API for Waste Classification
Serves the trained model via REST API
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
keras = tf.keras
import numpy as np
import cv2
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for Node backend communication

# Configuration
MODEL_PATH = 'model/waste_classifier_1.keras'
IMG_SIZE = 224
CLASS_NAMES = ['wet', 'dry']  # Must match training order

# Load model at startup
model = None

def load_model():
    """Load the trained model"""
    global model
    if os.path.exists(MODEL_PATH):
        model = keras.models.load_model(MODEL_PATH)
        print(f"✅ Model loaded from {MODEL_PATH}")
    else:
        print(f"❌ Model not found at {MODEL_PATH}")
        print("Please train the model first using: python train.py")

def preprocess_image(image_bytes):
    """
    Preprocess image for model prediction
    """
    # Convert bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Resize to model input size
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    # Normalize pixel values
    img = img.astype('float32') / 255.0
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    return img

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'running',
        'model_loaded': model is not None
    })

@app.route('/classify', methods=['POST'])
def classify():
    """
    Classify waste image as dry or wet
    
    Expected: multipart/form-data with 'image' file
    Returns: { "wasteType": "dry"|"wet", "confidence": 0.0-1.0 }
    """
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Please train the model first.'
        }), 500
    
    # Check if image is in request
    if 'image' not in request.files:
        return jsonify({
            'error': 'No image file provided'
        }), 400
    
    file = request.files['image']
    
    if file.filename == '':
        return jsonify({
            'error': 'Empty filename'
        }), 400
    
    try:
        # Read and preprocess image
        image_bytes = file.read()
        processed_image = preprocess_image(image_bytes)
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)

        # Handle different model output shapes:
        # - Binary classifier with sigmoid -> predictions shape: (1, 1)
        # - Two-class softmax -> predictions shape: (1, 2)
        if predictions.ndim == 2 and predictions.shape[1] == 1:
            # Sigmoid output: probability of class 'wet' (assumed)
            prob_wet = float(predictions[0][0])
            prob_dry = 1.0 - prob_wet
            predicted_idx = 1 if prob_wet >= 0.5 else 0
            waste_type = CLASS_NAMES[predicted_idx]
            confidence = prob_wet if predicted_idx == 1 else prob_dry
            preds = {
                'dry': prob_dry,
                'wet': prob_wet
            }
        elif predictions.ndim == 2 and predictions.shape[1] == 2:
            # Softmax output with two probabilities [dry, wet]
            prob_dry = float(predictions[0][0])
            prob_wet = float(predictions[0][1])
            predicted_idx = int(np.argmax(predictions[0]))
            waste_type = CLASS_NAMES[predicted_idx]
            confidence = prob_wet if predicted_idx == 1 else prob_dry
            preds = {
                'dry': prob_dry,
                'wet': prob_wet
            }
        else:
            # Unexpected output shape: return safe error
            return jsonify({
                'error': f'Unsupported model output shape: {predictions.shape}'
            }), 500

        # Return result
        return jsonify({
            'wasteType': waste_type,
            'confidence': float(confidence),
            'predictions': preds
        })
    
    except Exception as e:
        return jsonify({
            'error': f'Classification failed: {str(e)}'
        }), 500

if __name__ == '__main__':
    load_model()
    
    if model is None:
        print("\n⚠️  WARNING: Model not loaded!")
        print("The API will run but classification will fail.")
        print("Train the model first: python train.py\n")
    
    print("\n🚀 Starting Flask API on port 5001...")
    print("📡 Endpoints:")
    print("   - GET  /health   - Health check")
    print("   - POST /classify - Classify waste image")
    print("\n")
    
    app.run(host='0.0.0.0', port=5001, debug=True)
