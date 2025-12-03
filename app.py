import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights, densenet121
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from io import BytesIO

# ---------------- Device ----------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------- Image Preprocessing ----------------
transform = transforms.Compose([
    transforms.Resize((260, 260)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ---------------- Grad-CAM Module ----------------
class FeatureExtractor:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        for name, module in self.model.named_modules():
            if name == self.target_layer:
                self.hook_handles.append(module.register_forward_hook(forward_hook))
                self.hook_handles.append(module.register_backward_hook(backward_hook))

    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()

def generate_grad_cam(image, model, target_layer):
    extractor = FeatureExtractor(model, target_layer)
    model.eval()
    input_tensor = transform(image).unsqueeze(0).to(device).requires_grad_(True)
    output = model(input_tensor)
    class_idx = output.argmax().item()
    score = output[0, class_idx]
    score.backward()
    gradients = extractor.gradients
    activations = extractor.activations
    weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * activations, dim=1).squeeze()
    cam = torch.clamp(cam, min=0)
    cam -= cam.min()
    cam /= cam.max()
    cam = Image.fromarray(np.uint8(cam.cpu().numpy() * 255)).resize((image.width, image.height), resample=Image.BICUBIC)
    cam = np.array(cam)
    image_np = np.array(image)
    if image_np.max() <= 1.0:
        image_np = (image_np * 255).astype(np.uint8)
    heatmap = plt.cm.jet(cam / 255.0)[:, :, :3]
    overlay = (0.4 * heatmap + 0.6 * image_np / 255.0)
    overlay = np.uint8(255 * overlay)
    extractor.remove_hooks()
    return overlay

# ---------------- Models ----------------
@st.cache_resource(show_spinner=False)
def get_efficientnet_b2():
    weights = EfficientNet_B2_Weights.IMAGENET1K_V1
    model = efficientnet_b2(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load("best_efficientnet_b2.pth", map_location=device))
    model.to(device)
    return model

@st.cache_resource(show_spinner=False)
def get_densenet121():
    model = densenet121(pretrained=False)
    model.classifier = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(model.classifier.in_features, 2))
    model.load_state_dict(torch.load("best_densenet_model.pth", map_location=device))
    model.to(device)
    return model

# ---------------- Prediction ----------------
def predict_image(image, model):
    model.eval()
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        probs = F.softmax(output, dim=1)
        _, pred = torch.max(probs, 1)
        confidence = probs[0][pred].item()
    return pred.item(), confidence, probs[0].cpu().numpy()

# ---------------- Streamlit App ----------------
def main():
    st.set_page_config(page_title="🦷 Oral Cancer Detection", layout="wide")
    st.title("🦷 Oral Cancer Detection with Deep Learning")
    st.markdown("Upload an oral cavity image and get predictions from multiple models. 🎯")

    # Sidebar options
    st.sidebar.header("Settings")
    model_option = st.sidebar.selectbox("🤖 Choose Model:", ("EfficientNetB2", "DenseNet121", "Ensemble"))
    live_mode = st.sidebar.checkbox("🔍 Live Grad-CAM Explanation", value=False)

    uploaded_image = st.file_uploader("📤 Upload Image", type=["jpg", "jpeg", "png"])

    if uploaded_image:
        image = Image.open(uploaded_image).convert("RGB")
        effnet_model = get_efficientnet_b2()
        densenet_model = get_densenet121()
        class_map = {0: "Cancerous", 1: "Healthy"}

        # Predictions
        eff_pred, eff_conf, eff_probs = predict_image(image, effnet_model)
        den_pred, den_conf, den_probs = predict_image(image, densenet_model)

        if model_option == "EfficientNetB2":
            predictions = [("EfficientNetB2", eff_pred, eff_conf, eff_probs)]
        elif model_option == "DenseNet121":
            predictions = [("DenseNet121", den_pred, den_conf, den_probs)]
        else:  # Ensemble
            avg_probs = (eff_probs + den_probs) / 2
            ensemble_pred = np.argmax(avg_probs)
            ensemble_conf = avg_probs[ensemble_pred]
            predictions = [
                ("EfficientNetB2", eff_pred, eff_conf, eff_probs),
                ("DenseNet121", den_pred, den_conf, den_probs),
                ("Ensemble (Voting Mechanism)", ensemble_pred, ensemble_conf, avg_probs)
            ]

        # Layout with columns and tabs
        col1, col2 = st.columns([2, 1])
        with col1:
            tabs = st.tabs([name for name, _, _, _ in predictions])
            for tab, (name, pred, conf, probs) in zip(tabs, predictions):
                with tab:
                    st.subheader(f"{name} Prediction")
                    st.write(f"🧠 **Prediction:** {class_map[pred]}")
                    st.write(f"📊 **Confidence:** {conf*100:.2f}%")
                    st.bar_chart(probs)

            st.subheader("📈 Model Confidence Comparison")
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.barplot(x=[name for name, _, _, _ in predictions],
                        y=[conf*100 for _, _, conf, _ in predictions],
                        palette="Set2", ax=ax)
            ax.set_ylabel("Confidence (%)")
            st.pyplot(fig)

            # Download report
            df_report = pd.DataFrame({
                "Model": [name for name, _, _, _ in predictions],
                "Prediction": [class_map[p] for _, p, _, _ in predictions],
                "Confidence (%)": [f"{c*100:.2f}" for _, _, c, _ in predictions]
            })
            buffer = BytesIO()
            df_report.to_csv(buffer, index=False)
            st.download_button("📥 Download Prediction Report", data=buffer.getvalue(),
                               file_name="oral_cancer_prediction_report.csv", mime="text/csv")

        with col2:
            st.image(image, caption="🖼 Uploaded Image", width=400)
            if live_mode:
                st.subheader("🔍 Grad-CAM Visualizations")
                for name, model_obj in [("EfficientNetB2", effnet_model), ("DenseNet121", densenet_model)]:
                    if model_option in [name, "Ensemble"]:
                        st.write(f"🧠 {name} Grad-CAM")
                        target_layer = "features.8" if name=="EfficientNetB2" else "features.denseblock4"
                        cam = generate_grad_cam(image, model_obj, target_layer)
                        st.image(cam, caption=f"{name} Grad-CAM", width=400)

if __name__ == "__main__":
    main()
