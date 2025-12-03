# 🦷 Oral Cancer Detection with Deep Learning

A web-based application for automated oral cancer detection using ensemble deep learning models with explainable AI (Grad-CAM).

## 🎯 Features

- **Multi-Model Predictions**: EfficientNetB2 + DenseNet121 ensemble
- **Explainability**: Grad-CAM visualization shows model reasoning
- **Real-time Analysis**: Instant predictions with confidence scores
- **Comparative Analysis**: Side-by-side model comparison
- **Report Generation**: Export results as CSV

## 📊 Model Performance

| Model | Architecture | Input Size | Output Classes |
|-------|--------------|-----------|-----------------|
| EfficientNetB2 | Pre-trained ImageNet1K | 260×260 | 2 (Cancerous/Healthy) |
| DenseNet121 | Pre-trained | 260×260 | 2 (Cancerous/Healthy) |

## 🚀 Getting Started

### Prerequisites
```bash
Python 3.8+
CUDA 11.0+ (optional, for GPU acceleration)
```

### Installation
```bash
pip install -r requirements.txt
```

### Running the Application
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

## 📁 Project Structure

```
.
├── app.py                          # Main Streamlit application
├── Bot.py                          # Telegram bot integration
├── best_efficientnet_b2.pth        # EfficientNetB2 weights
├── best_densenet_model.pth         # DenseNet121 weights
└── best_swin_model.pth             # Swin Transformer weights (optional)
```

## 🔧 Usage

1. **Upload Image**: Click "📤 Upload Image" to select an oral cavity image
2. **Choose Model**: Select from EfficientNetB2, DenseNet121, or Ensemble
3. **Enable Explanations**: Toggle "🔍 Live Grad-CAM Explanation" for visualizations
4. **View Results**: Inspect predictions, confidence scores, and comparisons
5. **Download Report**: Export results as CSV

## 🧠 How It Works

### Prediction Pipeline
```
Input Image → Preprocessing → Model Inference → Softmax → Prediction
```

### Grad-CAM Explanation
- Extracts feature maps from target layers
- Computes gradients with respect to predictions
- Generates heatmaps showing important regions
- Overlays heatmap on original image

### Ensemble Voting
```
Ensemble Prediction = argmax((EffNet_probs + DenseNet_probs) / 2)
```

## 📊 Class Mapping

- **0**: Cancerous (⚠️ High Risk)
- **1**: Healthy (✅ All Clear)

## ⚙️ System Requirements

- **GPU**: NVIDIA GPU with CUDA support (recommended)
- **RAM**: Minimum 4GB, recommended 8GB+
- **Storage**: 500MB for models + dependencies

## 🔐 Important Notes

⚠️ **Disclaimer**: This application is for educational purposes. Do not use for clinical diagnosis without professional medical review.

## 🛠️ Technologies Used

- **Deep Learning**: PyTorch, TorchVision
- **Web Framework**: Streamlit
- **Visualization**: Matplotlib, Seaborn
- **Bot Integration**: python-telegram-bot

## 📈 Confidence Thresholds

| Confidence | Interpretation |
|-----------|-----------------|
| ≥90% | High confidence |
| 75-89% | Medium confidence |
| <75% | Low confidence |

## 🤖 Telegram Bot Integration

A Telegram bot (`Bot.py`) is available for real-time predictions:

```bash
python Bot.py
```

Send oral cavity images to the bot for instant analysis.

## 📝 Example Output

```
🧪 Prediction Results:

🔷 EfficientNetB2: Healthy (94.23% confidence)
✅🦷 Healthy - All Clear!

🔶 DenseNet121: Healthy (91.87% confidence)
✅🦷 Healthy - All Clear!

🤝 Ensemble (Voting): Healthy (93.05% confidence)
✅🦷 Healthy - All Clear!
```

## 🔗 Related Files

- [`app.py`](app.py) - Main Streamlit web application
- [`Bot.py`](Bot.py) - Telegram bot interface
- Model weights: `.pth` files (PyTorch format)

## 📚 References

- EfficientNet: [Paper](https://arxiv.org/abs/1905.11946)
- DenseNet: [Paper](https://arxiv.org/abs/1608.06993)
- Grad-CAM: [Paper](https://arxiv.org/abs/1610.02055)

## 📄 License

[Add your license here]

## 👨‍💻 Authors

[Add author information]

## 📞 Support

For issues or questions, please open an issue in the repository.

---

**⭐ If you find this project useful, please consider giving it a star!**
