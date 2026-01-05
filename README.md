# ML Service README

## Overview
Python-based waste classification microservice using CNN for dry/wet waste detection.

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Train model (requires dataset/dry and dataset/wet folders with images)
python train.py

# Start Flask API (port 5001)
python app.py

# Start Streamlit demo (port 8501)
streamlit run streamlit_app.py
```

## Architecture
- **train.py**: CNN model training (TensorFlow/Keras)
- **app.py**: Flask REST API for classification
- **streamlit_app.py**: Demo UI with auto-POST to Node backend

## Integration
Streamlit → Flask API → Node Backend (port 5000)

See `ml_service_guide.md` in artifacts for detailed setup instructions.
