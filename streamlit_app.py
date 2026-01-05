"""
Streamlit Demo App for Waste Classification
Allows users to upload images and see classification results
Automatically POSTs results to Node backend
"""

import streamlit as st
import requests
from PIL import Image
import io

# Configuration
FLASK_API_URL = "http://localhost:5001/classify"
NODE_BACKEND_URL = "http://localhost:5000/api/bins/{bin_id}/classify-waste"

# Page config
st.set_page_config(
    page_title="EcoRoute 360 - Waste Classifier",
    page_icon="♻️",
    layout="centered"
)

# Title
st.title("♻️ EcoRoute 360 Waste Classifier")
st.markdown("Upload an image to classify waste as **Dry** or **Wet**")

# Sidebar for bin selection
st.sidebar.header("⚙️ Configuration")
bin_id = st.sidebar.text_input(
    "Bin ID",
    value="BIN_TEST_ML",
    help="Enter the bin ID to update in the backend"
)

auto_post = st.sidebar.checkbox(
    "Auto-POST to Backend",
    value=True,
    help="Automatically send classification result to Node backend"
)

# File uploader
uploaded_file = st.file_uploader(
    "Choose an image...",
    type=['jpg', 'jpeg', 'png', 'jfif'],
    help="Upload a waste image (dry or wet)"
)

if uploaded_file is not None:
    # Display image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    # Classify button
    if st.button("🔍 Classify Waste", type="primary"):
        with st.spinner("Classifying..."):
            try:
                # Prepare image for API
                uploaded_file.seek(0)  # Reset file pointer
                files = {'image': uploaded_file}
                
                # Call Flask API
                response = requests.post(FLASK_API_URL, files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    waste_type = result['wasteType']
                    confidence = result['confidence']
                    
                    # Display result
                    st.success("✅ Classification Complete!")
                    
                    # Show result with color coding
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric(
                            label="Waste Type",
                            value=waste_type.upper(),
                            delta="Wet" if waste_type == "wet" else "Dry"
                        )
                    
                    with col2:
                        st.metric(
                            label="Confidence",
                            value=f"{confidence:.1%}"
                        )
                    
                    # Show detailed predictions
                    st.subheader("📊 Detailed Predictions")
                    predictions = result.get('predictions', {})
                    
                    dry_conf = predictions.get('dry', 0)
                    wet_conf = predictions.get('wet', 0)
                    
                    st.progress(dry_conf, text=f"Dry: {dry_conf:.1%}")
                    st.progress(wet_conf, text=f"Wet: {wet_conf:.1%}")
                    
                    # Auto-POST to backend
                    if auto_post:
                        st.divider()
                        st.subheader("🔗 Sending to Backend...")
                        
                        try:
                            backend_url = NODE_BACKEND_URL.format(bin_id=bin_id)
                            backend_payload = {
                                "wasteType": waste_type,
                                "confidence": confidence
                            }
                            
                            backend_response = requests.post(
                                backend_url,
                                json=backend_payload
                            )
                            
                            if backend_response.status_code == 200:
                                backend_data = backend_response.json()
                                st.success(f"✅ {backend_data.get('message', 'Backend updated!')}")
                                
                                # Show bin status
                                bin_data = backend_data.get('bin', {})
                                bin_status = bin_data.get('status', 'UNKNOWN')
                                
                                if bin_status == 'CRITICAL':
                                    st.error(f"⚠️ Bin {bin_id} is now CRITICAL!")
                                else:
                                    st.info(f"✅ Bin {bin_id} status: {bin_status}")
                            else:
                                st.error(f"❌ Backend error: {backend_response.text}")
                        
                        except Exception as e:
                            st.error(f"❌ Failed to connect to backend: {str(e)}")
                            st.info("Make sure Node backend is running on port 5000")
                
                else:
                    st.error(f"❌ Classification failed: {response.text}")
            
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.info("Make sure Flask API is running on port 5001")

# Instructions
with st.expander("ℹ️ How to Use"):
    st.markdown("""
    ### Steps:
    1. **Upload Image**: Choose a waste image (dry or wet)
    2. **Click Classify**: The ML model will analyze the image
    3. **View Results**: See the waste type and confidence score
    4. **Auto-POST**: Results are automatically sent to the backend (if enabled)
    
    ### Requirements:
    - Flask API running on port 5001 (`python app.py`)
    - Node backend running on port 5000 (`npm run dev`)
    - Trained model at `model/waste_classifier.h5`
    
    ### Waste Types:
    - **Dry Waste**: Paper, plastic, metal, glass
    - **Wet Waste**: Food scraps, organic matter
    """)

# Footer
st.divider()
st.caption("EcoRoute 360 - Smart Waste Management System")
