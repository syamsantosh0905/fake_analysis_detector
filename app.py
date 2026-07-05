import os
import sys
import tempfile
import io
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import torch
from torch import nn
from torchvision import transforms, models
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pickle
from textblob import TextBlob

# Disable TensorFlow warnings
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TORCH"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="Fakenticity - AI Deepfake Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------
# CONFIGURATION
# ---------------------------
try:
    from config import (
        DEVICE,
        TEXT_MODEL_PATH,
        IMAGE_MODEL_PATH,
        TOKENIZER_PATH,
        REVIEW_MODEL_PATH,
        IMAGE_LABELS,
        TEXT_LABELS
    )
except ImportError:
    # Fallback to inline configuration if config.py is missing
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    TEXT_MODEL_PATH = "./models/distilbert_fake_news.pt"
    IMAGE_MODEL_PATH = "./deepfake_images/resnet18_faces.pt"
    TOKENIZER_PATH = "./models/tokenizer_distilbert"
    REVIEW_MODEL_PATH = "./Fake_Reviews/models/reviewdetector_model.pkl"
    
    IMAGE_LABELS = ["fake", "real"]
    TEXT_LABELS = ["fake", "real"]

# ---------------------------
# CUSTOM CSS
# ---------------------------
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    }
    
    .stButton>button {
        border-radius: 12px;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        color: white;
        font-weight: 600;
        padding: 0.75rem 2rem;
        border: none;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton>button:hover {
        background: linear-gradient(90deg, #2563eb, #7c3aed);
        transform: translateY(-2px);
        box-shadow: 0 10px 25px rgba(59, 130, 246, 0.4);
    }
    
    .glass-card {
        background: rgba(30, 41, 59, 0.7);
        border-radius: 20px;
        padding: 2rem;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.1);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        margin-bottom: 1.5rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(139, 92, 246, 0.1));
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(148, 163, 184, 0.2);
        text-align: center;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(30, 41, 59, 0.5);
        border-radius: 12px;
        padding: 0.5rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #94a3b8;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        color: white;
    }
    
    h1 {
        background: linear-gradient(90deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        text-align: center;
        padding: 1rem 0;
    }
    
    .success-box {
        background: rgba(34, 197, 94, 0.1);
        border-left: 4px solid #22c55e;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .warning-box {
        background: rgba(239, 68, 68, 0.1);
        border-left: 4px solid #ef4444;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------
# IMAGE MODEL & PREPROCESSING
# ---------------------------
image_tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def pil_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    return image_tfm(pil_img).unsqueeze(0)

@st.cache_resource(show_spinner=False)
def load_image_model(model_path: str):
    """Load ResNet18 model for image deepfake detection"""
    if not os.path.exists(model_path):
        st.error(f"Image model not found at: {model_path}")
        return None
    
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    
    state = torch.load(model_path, map_location=DEVICE)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model

@st.cache_resource(show_spinner=False)
def load_text_model(model_path: str, tokenizer_path: str):
    """Load DistilBERT model for text/news deepfake detection"""
    if not os.path.exists(model_path):
        st.error(f"Text model not found at: {model_path}")
        return None, None
    
    tokenizer = DistilBertTokenizer.from_pretrained(tokenizer_path)
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", 
        num_labels=2
    )
    
    state = torch.load(model_path, map_location=DEVICE)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model, tokenizer

def analyze_sentiment_rating_match(text, rating):
    """
    STEP 1: Check if sentiment matches rating.
    Returns: (is_mismatch, reason, sentiment_score)
    """
    blob = TextBlob(text)
    sentiment = blob.sentiment.polarity  # -1 to 1
    
    # Define expected sentiment ranges for each rating
    expected_ranges = {
        1: (-1.0, -0.3),   # Very negative
        2: (-0.5, 0.0),    # Negative  
        3: (-0.2, 0.2),    # Neutral
        4: (0.0, 0.5),     # Positive
        5: (0.3, 1.0)      # Very positive
    }
    
    expected_min, expected_max = expected_ranges[rating]
    
    # Check for mismatch
    if sentiment < expected_min:
        if rating >= 4:
            return (True, f"Negative sentiment ({sentiment:.2f}) with high rating ({rating}⭐) - FAKE!", sentiment)
        else:
            return (False, "", sentiment)
    elif sentiment > expected_max:
        if rating <= 2:
            return (True, f"Positive sentiment ({sentiment:.2f}) with low rating ({rating}⭐) - FAKE!", sentiment)
        else:
            return (False, "", sentiment)
    
    # Check for contradictory words
    text_lower = text.lower()
    positive_words = ['good', 'great', 'excellent', 'amazing', 'love', 'best', 'perfect', 'awesome', 'fantastic', 'wonderful']
    negative_words = ['bad', 'terrible', 'awful', 'worst', 'hate', 'horrible', 'poor', 'disappointing', 'useless', 'waste']
    
    positive_count = sum(1 for word in positive_words if word in text_lower)
    negative_count = sum(1 for word in negative_words if word in text_lower)
    
    if rating <= 2 and positive_count >= 3:
        return (True, f"Found {positive_count} positive words in {rating}⭐ review - FAKE!", sentiment)
    
    if rating >= 4 and negative_count >= 3:
        return (True, f"Found {negative_count} negative words in {rating}⭐ review - FAKE!", sentiment)
    
    return (False, "", sentiment)

def extract_ai_human_patterns(text):
    """
    STEP 2: Analyze text for AI vs Human patterns.
    Returns: dictionary of pattern scores
    """
    text_lower = text.lower()
    words = text.split()
    word_count = max(len(words), 1)
    
    patterns = {}
    
    # AI INDICATORS (higher = more likely AI-generated)
    ai_formal_phrases = [
        'satisfactory', 'functional requirements', 'user experience',
        'advertised description', 'acceptable level', 'general usage',
        'observed results', 'viable option', 'individuals seeking',
        'standard functionality', 'intended', 'consistent with',
        'performed as expected', 'meets expectations', 'overall experience',
        'purchase decision', 'highly recommend'
    ]
    patterns['ai_formal_score'] = sum(1 for phrase in ai_formal_phrases if phrase in text_lower)
    
    # Passive voice (AI loves passive voice)
    passive_markers = ['was ', 'were ', 'been ', 'is ', 'are ']
    patterns['passive_voice'] = sum(text_lower.count(m) for m in passive_markers)
    
    # Perfect grammar indicators
    patterns['avg_word_length'] = np.mean([len(w) for w in words])
    patterns['long_words'] = sum(1 for w in words if len(w) > 8)
    
    # HUMAN INDICATORS (higher = more likely human-written)
    
    # Personal pronouns - humans use "I", "my", "me"
    personal_pronouns = [' i ', 'my ', 'me ', "i'm", "i've", "i'd"]
    patterns['personal_pronouns'] = sum(text_lower.count(p) for p in personal_pronouns)
    
    # Contractions - humans use them, AI avoids
    contractions = ["don't", "can't", "won't", "isn't", "wasn't", "haven't", 
                   "didn't", "wouldn't", "couldn't", "it's", "that's", "i'm"]
    patterns['contractions'] = sum(text_lower.count(c) for c in contractions)
    
    # Spelling mistakes / typos (rough approximation)
    unusual_patterns = ['rly', 'probly', 'tho', 'alot', 'definately', 'recieved']
    patterns['typos'] = sum(1 for pattern in unusual_patterns if pattern in text_lower)
    
    # Casual language
    casual_words = ['really', 'pretty', 'kinda', 'sorta', 'totally', 'definitely', 
                   'actually', 'literally', 'basically', 'honestly', 'lol', 'omg', 'yeah']
    patterns['casual_language'] = sum(1 for word in casual_words if word in text_lower)
    
    # Exclamations and emotions
    patterns['exclamations'] = text.count('!')
    patterns['questions'] = text.count('?')
    patterns['all_caps_words'] = sum(1 for w in words if w.isupper() and len(w) > 1)
    
    return patterns

def calculate_ai_score(patterns):
    """Calculate overall AI probability (0-100%)"""
    # AI indicators (positive contribution)
    ai_score = 0
    ai_score += patterns['ai_formal_score'] * 15  # Strong indicator
    ai_score += min(patterns['passive_voice'] * 3, 20)
    ai_score += min((patterns['avg_word_length'] - 4) * 5, 15) if patterns['avg_word_length'] > 4 else 0
    ai_score += min(patterns['long_words'] * 2, 15)
    
    # Human indicators (negative contribution to AI score)
    human_score = 0
    human_score += patterns['personal_pronouns'] * 5
    human_score += patterns['contractions'] * 8  # Strong human indicator
    human_score += patterns['typos'] * 10
    human_score += patterns['casual_language'] * 6
    human_score += patterns['exclamations'] * 2
    
    # Final AI probability
    final_score = max(0, min(100, ai_score - human_score + 50))
    return final_score

@st.cache_resource(show_spinner=False)
def load_review_model(model_path: str):
    """Load review detection model"""
    if not os.path.exists(model_path):
        st.error(f"Review model not found at: {model_path}")
        return None
    
    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"Error loading review model: {str(e)}")
        return None

def predict_review(model, text: str) -> Dict[str, float]:
    """Predict if review is fake or real"""
    features = extract_review_features(text)
    
    try:
        # Get prediction (0=real, 1=fake)
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        
        return {
            "fake": float(probabilities[1] * 100.0),
            "real": float(probabilities[0] * 100.0),
            "prediction": "FAKE" if prediction == 1 else "REAL"
        }
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return {"fake": 0.0, "real": 0.0, "prediction": "ERROR"}

# ---------------------------
# FACE DETECTION
# ---------------------------
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

def detect_faces(frame_rgb: np.ndarray, min_size=80) -> List[Tuple[int, int, int, int]]:
    """Detect faces and return bounding boxes"""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1, 
        minNeighbors=5, 
        minSize=(min_size, min_size)
    )
    return [(x, y, w, h) for (x, y, w, h) in faces]

def crop_face(frame_rgb: np.ndarray, bbox: Tuple[int, int, int, int]) -> Image.Image:
    """Crop face from frame given bounding box"""
    x, y, w, h = bbox
    crop = frame_rgb[y:y+h, x:x+w]
    return Image.fromarray(crop)

# ---------------------------
# PREDICTION FUNCTIONS
# ---------------------------
def predict_image(model: nn.Module, tensor: torch.Tensor) -> Dict[str, float]:
    """Predict if image is fake or real"""
    tensor = tensor.to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return {IMAGE_LABELS[i]: float(probs[i] * 100.0) for i in range(len(IMAGE_LABELS))}

def predict_text(model: nn.Module, tokenizer, text: str, max_length=128) -> Dict[str, float]:
    """Predict if text/news is fake or real"""
    encoding = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt"
    )
    
    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    
    return {TEXT_LABELS[i]: float(probs[i] * 100.0) for i in range(len(TEXT_LABELS))}

# ---------------------------
# GRAD-CAM FOR EXPLAINABILITY
# ---------------------------
class GradCAM:
    def __init__(self, model: nn.Module, target_layer):
        self.model = model
        self.device = DEVICE
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()
        
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, input_tensor: torch.Tensor, class_idx: int = None) -> np.ndarray:
        self.model.zero_grad()
        output = self.model(input_tensor.to(self.device))
        
        if class_idx is None:
            class_idx = int(output.softmax(1)[0].argmax())
        
        output[0, class_idx].backward(retain_graph=True)
        
        grads = self.gradients
        acts = self.activations
        
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().numpy()
        
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

def apply_gradcam_heatmap(pil_img: Image.Image, cam_map: np.ndarray) -> Image.Image:
    """Apply Grad-CAM heatmap overlay on image"""
    img = np.array(pil_img.convert("RGB"))
    h, w = img.shape[:2]
    
    cam_resized = cv2.resize((cam_map * 255).astype("uint8"), (w, h))
    heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap, 0.4, img[..., ::-1], 0.6, 0)[..., ::-1]
    
    return Image.fromarray(overlay)

# ---------------------------
# VIDEO PROCESSING
# ---------------------------
def process_video(video_path: str, model: nn.Module, sample_rate=30) -> pd.DataFrame:
    """Process video and analyze frames for deepfakes"""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    results = []
    frame_count = 0
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % sample_rate == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = detect_faces(frame_rgb)
            
            if faces:
                face_bbox = faces[0]
                face_img = crop_face(frame_rgb, face_bbox)
                tensor = pil_to_tensor(face_img)
                probs = predict_image(model, tensor)
                
                results.append({
                    "frame": frame_count,
                    "timestamp": frame_count / fps,
                    "manipulation_prob": probs["fake"],
                    "authentic_prob": probs["real"]
                })
        
        frame_count += 1
        progress_bar.progress(frame_count / total_frames)
        status_text.text(f"Processing frame {frame_count}/{total_frames}")
    
    cap.release()
    progress_bar.empty()
    status_text.empty()
    
    return pd.DataFrame(results)

# ---------------------------
# MAIN APP
# ---------------------------
def main():
    st.markdown("""
        <h1 style='text-align: center; font-size: 3rem; margin-bottom: 0.5rem;'>
            🔍 Fakenticity
        </h1>
        <p style='text-align: center; color: #94a3b8; font-size: 1.2rem; margin-bottom: 2rem;'>
            AI-Powered Deepfake Detection Suite
        </p>
    """, unsafe_allow_html=True)
    
    # Model status indicators
    col1, col2, col3 = st.columns(3)
    with col1:
        if os.path.exists(TEXT_MODEL_PATH):
            st.success("✅ Text Model Ready")
        else:
            st.error(f"❌ Text model not found at: {TEXT_MODEL_PATH}")
        
    with col2:
        if os.path.exists(IMAGE_MODEL_PATH):
            st.success("✅ Image/Video Model Ready")
        else:
            st.warning(f"⚠️ Image model not found at: {IMAGE_MODEL_PATH}")
        
    with col3:
        if os.path.exists(REVIEW_MODEL_PATH):
            st.success("✅ Review Model Ready")
        else:
            st.warning(f"⚠️ Review model not found at: {REVIEW_MODEL_PATH}")

    st.markdown("---")
    
    with st.sidebar:
        st.markdown("### 🎯 Select Detection Module")
        
        module = st.radio(
            "Choose analysis type:",
            ["📰 Text & News Detection", "🖼️ Image Detection", "🎥 Video Detection"],
            key="module_selector"
        )
        
        st.markdown("---")
        st.markdown("### ⚙️ Configuration")
        
        device_name = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
        st.info(f"🖥️ Running on: {device_name}")
        
        st.markdown("---")
        st.markdown("### 📖 About Fakenticity")
        st.markdown("""
        This AI-powered suite detects deepfakes across multiple media types:
        
        **Modules:**
        - 📰 Text & News Detection
        - 🖼️ Image Detection  
        - 🎥 Video Detection
        
        **Technologies:**
        - DistilBERT for text
        - ResNet18 for images/videos
        - Gradient Boosting for reviews
        """)
        
        st.markdown("---")
        st.markdown("### 🔧 Model Paths")
        with st.expander("View paths"):
            st.text(f"Text: {TEXT_MODEL_PATH}")
            st.text(f"Image: {IMAGE_MODEL_PATH}")
            st.text(f"Review: {REVIEW_MODEL_PATH}")
    
    with st.spinner("🔄 Loading AI models..."):
        if module == "📰 Text & News Detection":
            text_model, tokenizer = load_text_model(TEXT_MODEL_PATH, TOKENIZER_PATH)
            review_model = load_review_model(REVIEW_MODEL_PATH) # This is no longer directly used for prediction, but good to have for context
        elif module == "🖼️ Image Detection":
            image_model = load_image_model(IMAGE_MODEL_PATH)
        elif module == "🎥 Video Detection":
            image_model = load_image_model(IMAGE_MODEL_PATH)
    
    # ---------------------------
    # MODULE 1: TEXT & NEWS DETECTION
    # ---------------------------
    if module == "📰 Text & News Detection":
        # Sub-tabs for Text and Review analysis
        text_tab, review_tab = st.tabs(["📰 Fake News Detection", "⭐ Fake Review Detection"])
        
        # ---------------------------
        # TEXT ANALYSIS
        # ---------------------------
        with text_tab:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("## 📰 Fake News Detection")
            st.markdown("Analyze text content to detect misinformation and fake news.")
            
            input_method = st.radio("Input Method", ["Type Text", "Upload File"], horizontal=True, key="text_input_method")
            
            text_input = ""
            if input_method == "Type Text":
                text_input = st.text_area(
                    "Enter text to analyze",
                    height=200,
                    placeholder="Paste news article or text content here...",
                    key="text_area_input"
                )
            else:
                uploaded_file = st.file_uploader("Upload text file", type=["txt"], key="text_file_upload")
                if uploaded_file:
                    text_input = uploaded_file.read().decode("utf-8")
                    st.text_area("File content", text_input, height=200, disabled=True, key="text_file_display")
            
            if st.button("🔍 Analyze Text", key="analyze_text"):
                if text_input and text_model and tokenizer:
                    with st.spinner("Analyzing text..."):
                        probs = predict_text(text_model, tokenizer, text_input)
                        
                        fake_prob = probs["fake"]
                        real_prob = probs["real"]
                        prediction = "FAKE" if fake_prob > real_prob else "REAL"
                        
                        # Results
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.markdown("### Prediction")
                            color = "#ef4444" if prediction == "FAKE" else "#22c55e"
                            st.markdown(f"<h2 style='color:{color}'>{prediction}</h2>", unsafe_allow_html=True)
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col2:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.markdown("### Fake Probability")
                            st.markdown(f"<h2 style='color:#ef4444'>{fake_prob:.1f}%</h2>", unsafe_allow_html=True)
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col3:
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.markdown("### Real Probability")
                            st.markdown(f"<h2 style='color:#22c55e'>{real_prob:.1f}%</h2>", unsafe_allow_html=True)
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        # Probability chart
                        fig, ax = plt.subplots(figsize=(8, 4), facecolor='none')
                        ax.barh(["Fake", "Real"], [fake_prob, real_prob], color=["#ef4444", "#22c55e"])
                        ax.set_xlabel("Probability (%)", color='white')
                        ax.set_xlim(0, 100)
                        ax.tick_params(colors='white')
                        ax.spines['bottom'].set_color('white')
                        ax.spines['left'].set_color('white')
                        ax.spines['top'].set_visible(False)
                        ax.spines['right'].set_visible(False)
                        st.pyplot(fig, use_container_width=True)
                        plt.close()
                else:
                    st.warning("Please enter text to analyze.")
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        # ---------------------------
        # REVIEW ANALYSIS
        # ---------------------------
        with review_tab:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("## ⭐ Two-Step Review Detection")
            st.markdown("**Step 1:** Check sentiment-rating match | **Step 2:** Analyze AI vs Human patterns")
            
            review_sub_tab1, review_sub_tab2 = st.tabs(["Single Review", "Batch Analysis"])
            
            with review_sub_tab1:
                st.markdown("### Analyze a Single Review")
                
                review_text = st.text_area(
                    "Paste your review here:",
                    height=200,
                    placeholder="I honestly didn't expect much, but this product surprised me. The quality feels premium...",
                    key="review_text_single"
                )
                
                rating = st.selectbox(
                    "⭐ Star Rating (required for sentiment-rating check):",
                    options=[1, 2, 3, 4, 5],
                    index=2,
                    key="review_rating"
                )
                
                if st.button("🔍 Analyze Review", key="analyze_review_btn", type="primary"):
                    if not review_text.strip():
                        st.warning("⚠️ Please enter a review to analyze.")
                    else:
                        st.markdown("---")
                        
                        # STEP 1: Sentiment-Rating Check
                        st.markdown("### 📊 Step 1: Sentiment-Rating Analysis")
                        
                        is_mismatch, mismatch_reason, sentiment = analyze_sentiment_rating_match(review_text, rating)
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Text Sentiment", f"{sentiment:.2f}", help="-1 (negative) to +1 (positive)")
                        with col2:
                            st.metric("Star Rating", f"{rating}⭐")
                        with col3:
                            if is_mismatch:
                                st.metric("Match Status", "🚨 MISMATCH")
                            else:
                                st.metric("Match Status", "✅ Aligned")
                        
                        if is_mismatch:
                            st.error(f"🚨 **FAKE REVIEW DETECTED**")
                            st.markdown(f"**Reason:** {mismatch_reason}")
                            st.markdown("**Verdict:** Review sentiment does not match the star rating - clear sign of a fake review.")
                        else:
                            st.success("✅ Sentiment matches rating - proceeding to Step 2...")
                            
                            # STEP 2: AI vs Human Pattern Analysis
                            st.markdown("---")
                            st.markdown("### 🤖 Step 2: AI vs Human Pattern Analysis")
                            
                            patterns = extract_ai_human_patterns(review_text)
                            ai_probability = calculate_ai_score(patterns)
                            
                            # Display overall verdict
                            if ai_probability >= 70:
                                st.error("🤖 **AI-GENERATED (FAKE)**")
                            elif ai_probability >= 40:
                                st.warning("⚠️ **SUSPICIOUS - Possibly AI-Generated**")
                            else:
                                st.success("✅ **HUMAN-WRITTEN (GENUINE)**")
                            
                            st.metric("AI Probability", f"{ai_probability:.0f}%")
                            
                            # Show pattern breakdown
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.markdown("**🚩 AI Indicators (Red Flags)**")
                                st.metric("Formal/Corporate Phrases", patterns['ai_formal_score'])
                                st.metric("Passive Voice Usage", patterns['passive_voice'])
                                st.metric("Average Word Length", f"{patterns['avg_word_length']:.1f} chars")
                                st.metric("Long Words (>8 chars)", patterns['long_words'])
                                
                                if patterns['ai_formal_score'] >= 3:
                                    st.error("⚠️ High formal language - typical of AI")
                                if patterns['passive_voice'] >= 4:
                                    st.error("⚠️ Excessive passive voice - AI pattern")
                            
                            with col2:
                                st.markdown("**✅ Human Indicators (Good Signs)**")
                                st.metric("Personal Pronouns (I, my, me)", patterns['personal_pronouns'])
                                st.metric("Contractions (don't, can't)", patterns['contractions'])
                                st.metric("Casual Language", patterns['casual_language'])
                                st.metric("Exclamations (!)", patterns['exclamations'])
                                
                                if patterns['contractions'] == 0 and len(review_text.split()) > 15:
                                    st.warning("⚠️ No contractions - AI often writes formally")
                                if patterns['personal_pronouns'] == 0:
                                    st.warning("⚠️ No personal pronouns - lacks human touch")
                            
                            # Detailed explanation
                            st.markdown("---")
                            st.markdown("### 💡 Analysis Explanation")
                            
                            if ai_probability >= 70:
                                st.markdown("""
                                **Why this is likely AI-generated:**
                                - Uses hyperformal/corporate language rarely found in real reviews
                                - Perfect grammar with no contractions or casual tone
                                - Lacks personal pronouns and emotional expressions
                                - Reads like a product description, not a personal experience
                                """)
                            elif ai_probability >= 40:
                                st.markdown("""
                                **Mixed signals detected:**
                                - Some AI patterns present (formal language, passive voice)
                                - But also has some human characteristics
                                - Could be a well-written human review or edited AI text
                                """)
                            else:
                                st.markdown("""
                                **Why this is likely human-written:**
                                - Uses contractions and casual language naturally
                                - Contains personal pronouns (I, my, me)
                                - Has emotional expressions and personal tone
                                - Reads like authentic personal experience
                                """)
            
            with review_sub_tab2:
                st.markdown("### Batch Analysis")
                st.info("📁 Upload a CSV file with 'text_' and 'rating' columns")
                
                uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'], key="review_batch_upload")
                
                if uploaded_file is not None:
                    import pandas as pd
                    
                    try:
                        df = pd.read_csv(uploaded_file)
                        
                        if 'text_' not in df.columns or 'rating' not in df.columns:
                            st.error("❌ CSV must contain both 'text_' and 'rating' columns.")
                        else:
                            st.write(f"📊 Loaded {len(df)} reviews")
                            
                            if st.button("🔍 Analyze All Reviews", type="primary", key="batch_analyze_btn"):
                                with st.spinner("Analyzing reviews..."):
                                    results = []
                                    
                                    for idx, row in df.iterrows():
                                        text = str(row['text_'])
                                        rating = int(row['rating'])
                                        
                                        # Step 1: Sentiment-rating check
                                        is_mismatch, reason, sentiment = analyze_sentiment_rating_match(text, rating)
                                        
                                        if is_mismatch:
                                            results.append({
                                                'text_': text,
                                                'rating': rating,
                                                'prediction': 'FAKE',
                                                'reason': 'Sentiment-Rating Mismatch',
                                                'details': reason,
                                                'ai_probability': 100
                                            })
                                        else:
                                            # Step 2: AI pattern analysis
                                            patterns = extract_ai_human_patterns(text)
                                            ai_prob = calculate_ai_score(patterns)
                                            
                                            if ai_prob >= 70:
                                                verdict = 'FAKE (AI-Generated)'
                                            elif ai_prob >= 40:
                                                verdict = 'SUSPICIOUS'
                                            else:
                                                verdict = 'GENUINE'
                                            
                                            results.append({
                                                'text_': text,
                                                'rating': rating,
                                                'prediction': verdict,
                                                'reason': 'AI Pattern Analysis',
                                                'details': f"AI Probability: {ai_prob:.0f}%",
                                                'ai_probability': ai_prob
                                            })
                                    
                                    results_df = pd.DataFrame(results)
                                    
                                    st.success("✅ Analysis complete!")
                                    
                                    # Summary
                                    col1, col2, col3 = st.columns(3)
                                    with col1:
                                        st.metric("Total Reviews", len(results_df))
                                    with col2:
                                        fake_count = results_df['prediction'].str.contains('FAKE').sum()
                                        st.metric("Fake Reviews", fake_count)
                                    with col3:
                                        genuine_count = (results_df['prediction'] == 'GENUINE').sum()
                                        st.metric("Genuine Reviews", genuine_count)
                                    
                                    # Show results
                                    st.dataframe(results_df)
                                    
                                    # Download
                                    csv = results_df.to_csv(index=False)
                                    st.download_button(
                                        "📥 Download Results",
                                        csv,
                                        "review_analysis_results.csv",
                                        "text/csv",
                                        key="download_batch_results"
                                    )
                    
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    # ---------------------------
    # MODULE 2: IMAGE DETECTION
    # ---------------------------
    elif module == "🖼️ Image Detection":
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("## 🖼️ Image Deepfake Detection")
        st.markdown("Detect manipulated faces and deepfakes in images with AI explainability.")
        
        uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
        
        if uploaded_image:
            img = Image.open(uploaded_image).convert("RGB")
            
            col1, col2 = st.columns(2)
            with col1:
                st.image(img, caption="Uploaded Image", width=400)
            
            if st.button("🔍 Analyze Image", key="analyze_image"):
                if image_model:
                    with st.spinner("Detecting faces and analyzing..."):
                        img_array = np.array(img)
                        faces = detect_faces(img_array)
                        
                        if faces:
                            # Analyze first face
                            face_img = crop_face(img_array, faces[0])
                            tensor = pil_to_tensor(face_img)
                            probs = predict_image(image_model, tensor)
                            
                            fake_prob = probs["fake"]
                            real_prob = probs["real"]
                            prediction = "FAKE" if fake_prob > real_prob else "REAL"
                            
                            # Results
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                st.markdown("### Prediction")
                                color = "#ef4444" if prediction == "FAKE" else "#22c55e"
                                st.markdown(f"<h2 style='color:{color}'>{prediction}</h2>", unsafe_allow_html=True)
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            with col2:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                st.markdown("### Confidence")
                                conf = max(fake_prob, real_prob)
                                st.markdown(f"<h2>{conf:.1f}%</h2>", unsafe_allow_html=True)
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            with col3:
                                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                st.markdown("### Faces Detected")
                                st.markdown(f"<h2>{len(faces)}</h2>", unsafe_allow_html=True)
                                st.markdown('</div>', unsafe_allow_html=True)
                            
                            # Visualization
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.image(face_img, caption="Detected Face", width=300)
                            
                            with col2:
                                # Probability pie chart
                                fig, ax = plt.subplots(figsize=(6, 6), facecolor='none')
                                colors = ["#ef4444", "#22c55e"]
                                ax.pie(
                                    [fake_prob, real_prob],
                                    labels=["Fake", "Real"],
                                    autopct='%1.1f%%',
                                    colors=colors,
                                    textprops={'color': 'white', 'fontsize': 12}
                                )
                                st.pyplot(fig, use_container_width=True)
                                plt.close()
                            
                            with col3:
                                # Grad-CAM heatmap
                                try:
                                    with st.spinner("Generating explainability map..."):
                                        gradcam = GradCAM(image_model, image_model.layer4[-1])
                                        cam_map = gradcam(tensor)
                                        heatmap_img = apply_gradcam_heatmap(face_img, cam_map)
                                        st.image(heatmap_img, caption="Grad-CAM Heatmap", width=300)
                                except Exception as e:
                                    st.error(f"Grad-CAM failed: {str(e)}")
                        else:
                            st.error("❌ No faces detected in the image. Please upload an image with visible faces.")
                else:
                    st.error("Image model not loaded.")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # ---------------------------
    # MODULE 3: VIDEO DETECTION
    # ---------------------------
    elif module == "🎥 Video Detection":
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("## 🎥 Video Deepfake Detection")
        st.markdown("Analyze videos frame-by-frame to detect deepfake manipulations.")
        
        uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
        
        if uploaded_video:
            # Check file size (400MB limit)
            file_size_mb = uploaded_video.size / (1024 * 1024)
            if file_size_mb > 400:
                st.error(f"File size ({file_size_mb:.1f}MB) exceeds 400MB limit. Please upload a smaller video.")
            else:
                try:
                    # Save video to temp file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
                        tmp_file.write(uploaded_video.read())
                        video_path = tmp_file.name
                    
                    st.video(video_path)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        sample_rate = st.slider("Frame sampling rate", 10, 60, 30, 
                                                help="Analyze every Nth frame")
                    with col2:
                        st.markdown("")  # spacing
                    
                    if st.button("🔍 Analyze Video", key="analyze_video"):
                        if image_model:
                            results_df = process_video(video_path, image_model, sample_rate)
                            
                            if not results_df.empty:
                                avg_manipulation_prob = results_df["manipulation_prob"].mean()
                                avg_authentic_prob = results_df["authentic_prob"].mean()
                                total_frames = len(results_df)
                                
                                col1, col2, col3 = st.columns(3)
                                
                                with col1:
                                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                    st.markdown("### Frames Analyzed")
                                    st.markdown(f"<h2>{total_frames}</h2>", unsafe_allow_html=True)
                                    st.markdown('</div>', unsafe_allow_html=True)
                                
                                with col2:
                                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                    st.markdown("### Manipulation Probability")
                                    st.markdown(f"<h2 style='color:#ef4444'>{avg_manipulation_prob:.1f}%</h2>", unsafe_allow_html=True)
                                    st.markdown('</div>', unsafe_allow_html=True)
                                
                                with col3:
                                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                                    st.markdown("### Authenticity Probability")
                                    st.markdown(f"<h2 style='color:#22c55e'>{avg_authentic_prob:.1f}%</h2>", unsafe_allow_html=True)
                                    st.markdown('</div>', unsafe_allow_html=True)
                                
                                st.markdown("### 📈 Manipulation Probability Timeline")
                                fig, ax = plt.subplots(figsize=(12, 4), facecolor='none')
                                
                                colors = ["#ef4444" if p > 50 else "#22c55e" for p in results_df["manipulation_prob"]]
                                ax.scatter(results_df["timestamp"], results_df["manipulation_prob"], c=colors, alpha=0.6, s=50)
                                ax.axhline(y=50, color='white', linestyle='--', alpha=0.3, label='Threshold')
                                ax.set_xlabel("Time (seconds)", color='white')
                                ax.set_ylabel("Manipulation Probability (%)", color='white')
                                ax.set_ylim(0, 100)
                                ax.tick_params(colors='white')
                                ax.spines['bottom'].set_color('white')
                                ax.spines['left'].set_color('white')
                                ax.spines['top'].set_visible(False)
                                ax.spines['right'].set_visible(False)
                                ax.grid(alpha=0.1)
                                st.pyplot(fig, use_container_width=True)
                                plt.close()
                                
                                # Data table
                                st.markdown("### 📋 Detailed Results")
                                st.dataframe(
                                    results_df.style.format({
                                        "timestamp": "{:.2f}s",
                                        "manipulation_prob": "{:.1f}%",
                                        "authentic_prob": "{:.1f}%"
                                    }),
                                    use_container_width=True
                                )
                            else:
                                st.warning("No faces detected in video frames.")
                            
                            # Cleanup
                            os.unlink(video_path)
                except Exception as e:
                    st.error(f"Error loading video: {str(e)}")
                    st.info("Try uploading a smaller video file or a different format.")
        
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
