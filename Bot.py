### command : python Bot.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import efficientnet_b2, densenet121
from PIL import Image
import numpy as np
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, CallbackContext
import logging
import os

# Logging
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    level=logging.INFO)
logger = logging.getLogger(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Transform
transform = transforms.Compose([
    transforms.Resize((260, 260)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Loaders
def get_efficientnet_b2():
    model = efficientnet_b2(pretrained=False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load("best_efficientnet_b2.pth", map_location=device))
    model.to(device).eval()
    return model

def get_densenet121():
    model = densenet121(pretrained=False)
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.classifier.in_features, 2)
    )
    model.load_state_dict(torch.load("best_densenet_model.pth", map_location=device))
    model.to(device).eval()
    return model

# Prediction
def predict_image(image, model):
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        probs = F.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1)
        confidence = probs[0][pred].item()
    return pred.item(), confidence, probs[0].cpu().numpy()

# Emoji message 🎉
def get_emoji(pred, confidence):
    if pred == 0:
        if confidence >= 0.90:
            return "⚠️🔬 *High Risk of Cancer Detected!*"
        elif confidence >= 0.75:
            return "⚠️ *Possible Cancer Signs.*"
        else:
            return "🧐 *Slight Risk - Consider Further Checkup.*"
    else:
        if confidence >= 0.90:
            return "✅🦷 *Healthy - All Clear!*"
        elif confidence >= 0.75:
            return "🙂 *Probably Healthy - Stay Observant!*"
        else:
            return "🤔 *Likely Healthy - But Stay Aware.*"

# Start command
async def start(update: Update, context: CallbackContext) -> None:
    await update.message.reply_text("👋 Welcome to *Oral Cancer Detection Bot!* 🤖\n\n📸 Send me an image of an oral cavity (as photo or file) to start!", parse_mode="Markdown")

# Handle both photo and document images
async def handle_image(update: Update, context: CallbackContext) -> None:
    user_id = update.message.from_user.id
    try:
        thinking_msg = await update.message.reply_text("🧠 *Model is thinking... Please wait...*", parse_mode="Markdown")

        # Detect photo or image file
        file = None
        image_path = None
        if update.message.photo:
            file = await update.message.photo[-1].get_file()
            image_path = f"{user_id}_photo.jpg"
        elif update.message.document and update.message.document.mime_type.startswith("image/"):
            file = await update.message.document.get_file()
            ext = os.path.splitext(update.message.document.file_name)[-1]
            image_path = f"{user_id}_document{ext}"
        else:
            await thinking_msg.delete()
            await update.message.reply_text("❌ Please upload a valid image (JPG, PNG, etc.) as photo or file.")
            return

        await file.download_to_drive(image_path)
        image = Image.open(image_path).convert("RGB")

        # Load models once
        if not hasattr(handle_image, "effnet_model"):
            handle_image.effnet_model = get_efficientnet_b2()
            handle_image.densenet_model = get_densenet121()

        effnet_model = handle_image.effnet_model
        densenet_model = handle_image.densenet_model

        # Predict
        eff_pred, eff_conf, eff_probs = predict_image(image, effnet_model)
        den_pred, den_conf, den_probs = predict_image(image, densenet_model)
        ensemble_probs = (eff_probs + den_probs) / 2
        ensemble_pred = np.argmax(ensemble_probs)
        ensemble_conf = ensemble_probs[ensemble_pred]

        class_map = {0: "Cancerous", 1: "Healthy"}

        response = f"🧪 *Prediction Results*:\n\n"
        response += f"🔷 EfficientNetB2: *{class_map[eff_pred]}* ({eff_conf*100:.2f}% confidence)\n{get_emoji(eff_pred, eff_conf)}\n\n"
        response += f"🔶 DenseNet121: *{class_map[den_pred]}* ({den_conf*100:.2f}% confidence)\n{get_emoji(den_pred, den_conf)}\n\n"
        response += f"🤝 Ensemble (Voting): *{class_map[ensemble_pred]}* ({ensemble_conf*100:.2f}% confidence)\n{get_emoji(ensemble_pred, ensemble_conf)}"

        await thinking_msg.delete()
        await update.message.reply_text(response, parse_mode="Markdown")

    except Exception as e:
        logger.error(f"Error processing image: {e}")
        await update.message.reply_text("❌ There was an error processing the image. Please try again.")

# Error logging
def error(update: Update, context: CallbackContext) -> None:
    logger.warning(f"Update caused error: {context.error}")

# Main
def main() -> None:
    token = "8050320699:AAGbAKGt0ZMEUsMkPksV1BXgCQ53I5yUoNE"
    application = Application.builder().token(token).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_image))
    application.add_error_handler(error)

    application.run_polling()

if __name__ == '__main__':
    main()
