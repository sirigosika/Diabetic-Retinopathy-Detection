import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from PIL import Image
import gradio as gr
from torchvision import transforms


# ===============================
# ✅ Load Model (FULL MODEL FIX)
# ===============================
device = torch.device("cpu")

# Since your .pth contains full model
model = torch.load("model.pth", map_location=device, weights_only=False)
model.to(device)
model.eval()


# ===============================
# ✅ Preprocessing
# ===============================
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])


# ===============================
# ✅ Class Info
# ===============================
CLASS_INFO = {
    "No DR": "No signs of diabetic retinopathy. Eyes are healthy. Maintain regular checkups.",
    "Mild": "Very early stage. Small abnormalities detected. Regular monitoring is recommended.",
    "Moderate": "Noticeable damage to blood vessels. Consult an eye specialist soon.",
    "Severe": "Significant damage. High risk of vision loss. Immediate medical attention needed.",
    "Proliferative DR": "Advanced stage. New abnormal blood vessels forming. Urgent treatment required."
}

CLASS_NAMES = list(CLASS_INFO.keys())


# ===============================
# ✅ Prediction Function
# ===============================
def predict(image):
    if image is None:
        return {}, "Please upload an image."

    image = Image.fromarray(image).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()

    pred_class = CLASS_NAMES[pred_idx]

    return (
        {CLASS_NAMES[i]: float(probs[0][i]) for i in range(len(CLASS_NAMES))},
        f"### 🧾 Prediction: {pred_class}\n\n{CLASS_INFO[pred_class]}"
    )


# ===============================
# ✅ UI
# ===============================
with gr.Blocks() as demo:

    gr.Markdown("""
    # 🩺 Diabetic Retinopathy Detection
    Upload a retinal image and get the DR stage prediction.
    """)

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="numpy", label="📤 Upload Retinal Image")
            predict_btn = gr.Button("🔍 Analyze")

        with gr.Column():
            output_label = gr.Label(label="📊 Prediction Probabilities")
            output_text = gr.Markdown(label="🧠 Explanation")

    predict_btn.click(
        fn=predict,
        inputs=image_input,
        outputs=[output_label, output_text]
    )

    gr.Markdown("""
    ---
    ⚠️ This is an AI-based tool and not a substitute for medical advice.
    """)


# ===============================
# ✅ Launch (FIXED)
# ===============================
demo.launch(server_name="127.0.0.1", server_port=7860)  