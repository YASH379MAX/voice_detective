#!/usr/bin/env python
# coding: utf-8

# In[63]:


import gradio as gr
import joblib
import librosa
import numpy as np


MODEL = joblib.load("voice_model.pkl")
SCALER = joblib.load("scaler.pkl")

def extract_features(path):
    audio, sr = librosa.load(path, sr=16000, mono=True)

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

    return mfcc.mean(axis=1).reshape(1, -1)

def predict(audio_path):
    if audio_path is None:
        return "No audio provided", None
    feats = extract_features(audio_path)
    feats = SCALER.transform(feats)
    probs = MODEL.predict_proba(feats)[0]
    label = MODEL.predict(feats)[0]
    conf = float(np.max(probs))
    
    # IMAGE LOGIC
    if label == 1:
        result = f"🤖 AI GENERATED ({round(conf,3)})"
        image_path = "imgae/ai/imge.jpeg"
    else:
        result = f"👨 HUMAN ({round(conf,3)})"
        image_path = "imgae/human/imi.jpg"

    return result, image_path
custom_css = """
html, body, .gradio-container {
    background: linear-gradient(135deg, #e0f7fa, #ffffff) !important;
    font-family: 'Segoe UI', sans-serif;
}

/* Glass Card */
.card {
    background: white !important;
    padding: 35px;
    border-radius: 15px;
    box-shadow: 0px 6px 20px rgba(0,0,0,0.08);
}
/* Text Color */
 h2,  label {
    color: white !important;
}
 h1,p {
    color: black !important;
}

.gradio-container::after {
    content:"";
    position:fixed;
    inset:0;
    background:linear-gradient(
        rgba(0,0,0,0.2),
        rgba(0,0,0,0.6)
    );
    pointer-events:none;
}

/* Button Style */
.gr-button {
    background-color: black !important;
    color: white !important;
    border-radius: 30px !important;
    padding: 12px 25px !important;
    font-size: 16px !important;
}

/* Inputs */
.gr-input, .gr-textbox, .gr-number {
    background: rgba(255,255,255) !important;
    border-radius: 10px !important;
    box-shadow: 0 0 25px rgba(0,0,0,0.3);
}

/* IMAGE FULL WIDTH FIX */
.full-image img {
    width: 100% !important;
    height: 400px !important;
    object-fit: cover !important;
    border-radius: 20px !important;
}

/* remove side padding */
.full-image {
    padding: 0 !important;
}
"""


with gr.Blocks() as demo:

    
    gr.Markdown("# 🎤 AI vs Human Voice Detector")
    gr.Markdown("Upload or Record Voice to Detect Source")

    with gr.Column(elem_classes="card"):
        audio_input = gr.Audio(
            sources=["upload","microphone"],
            type="filepath",
            label="Upload or Record Voice"
        )

        detect_btn = gr.Button("Detect Voice")

        prediction_output = gr.Textbox(label="Prediction")
        
        result_image = gr.Image(
            label="Detected Source",
            height=400,
            
            container=True,
            elem_classes="full-image"
)     
    detect_btn.click(
        fn=predict,
        inputs=audio_input,
        outputs=[prediction_output, result_image]
    )

import os

if os.environ.get("PORT"):   # Render environment
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT"))
    )
else:   # Local / Jupyter
    demo.launch(css=custom_css)


# In[ ]:




