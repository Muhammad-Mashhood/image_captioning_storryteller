import streamlit as st
import torch
import torch.nn as nn
import pickle
import os
from PIL import Image
from torchvision import models, transforms

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Neural Storyteller — AI Image Captioning",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Premium Dark Theme CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ── Global ── */
    .stApp {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(160deg, #0f0c29 0%, #1a1a3e 40%, #24243e 70%, #1a0a2e 100%);
        color: #e2e8f0;
    }

    /* ── Main container ── */
    .block-container {
        max-width: 900px !important;
        padding-top: 2rem !important;
    }

    /* ── Hide default elements ── */
    #MainMenu, footer, header { visibility: hidden; }


    /* ── Animated gradient header ── */
    .hero-title {
        text-align: center;
        font-size: 3.2rem;
        font-weight: 800;
        letter-spacing: -1px;
        background: linear-gradient(270deg, #667eea, #764ba2, #f093fb, #667eea);
        background-size: 600% 600%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradientShift 6s ease infinite;
        margin-bottom: 0.2rem;
        line-height: 1.2;
    }
    @keyframes gradientShift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .hero-subtitle {
        text-align: center;
        font-size: 1.05rem;
        color: #94a3b8;
        font-weight: 400;
        margin-bottom: 1.5rem;
        letter-spacing: 0.3px;
    }

    /* ── Tech badges ── */
    .badge-row {
        display: flex;
        justify-content: center;
        gap: 0.6rem;
        flex-wrap: wrap;
        margin-bottom: 2rem;
    }
    .tech-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.4rem 0.9rem;
        border-radius: 50px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        border: 1px solid rgba(255,255,255,0.08);
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .tech-badge:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    .badge-encoder { background: rgba(16, 185, 129, 0.15); color: #6ee7b7; }
    .badge-decoder { background: rgba(139, 92, 246, 0.15); color: #c4b5fd; }
    .badge-dataset { background: rgba(59, 130, 246, 0.15); color: #93c5fd; }

    /* ── Divider ── */
    .glass-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(139,92,246,0.3), rgba(102,126,234,0.3), transparent);
        margin: 1.5rem 0 2rem 0;
        border: none;
    }

    /* ── Upload area ── */
    .stFileUploader > div > div {
        background: rgba(255,255,255,0.03) !important;
        border: 2px dashed rgba(139, 92, 246, 0.3) !important;
        border-radius: 16px !important;
        transition: all 0.3s ease !important;
    }
    .stFileUploader > div > div:hover {
        border-color: rgba(139, 92, 246, 0.6) !important;
        background: rgba(139, 92, 246, 0.05) !important;
        box-shadow: 0 0 30px rgba(139, 92, 246, 0.1) !important;
    }
    .stFileUploader label {
        color: #c4b5fd !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
    }

    /* ── Image container ── */
    .image-frame {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 20px;
        padding: 0.8rem;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        margin-bottom: 1.5rem;
    }
    .image-frame img {
        border-radius: 14px;
    }

    /* ── Caption cards ── */
    .caption-section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .caption-card {
        position: relative;
        border-radius: 18px;
        padding: 1.6rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(20px);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        overflow: hidden;
    }
    .caption-card:hover {
        transform: translateY(-3px);
    }

    .card-greedy {
        background: rgba(102, 126, 234, 0.08);
        border: 1px solid rgba(102, 126, 234, 0.2);
        box-shadow: 0 4px 24px rgba(102, 126, 234, 0.1);
    }
    .card-greedy:hover {
        box-shadow: 0 8px 40px rgba(102, 126, 234, 0.2);
    }
    .card-greedy::before {
        content: '';
        position: absolute;
        left: 0; top: 0; bottom: 0;
        width: 4px;
        background: linear-gradient(180deg, #667eea, #764ba2);
        border-radius: 4px 0 0 4px;
    }

    .card-beam {
        background: rgba(240, 147, 251, 0.06);
        border: 1px solid rgba(240, 147, 251, 0.18);
        box-shadow: 0 4px 24px rgba(240, 147, 251, 0.08);
    }
    .card-beam:hover {
        box-shadow: 0 8px 40px rgba(240, 147, 251, 0.18);
    }
    .card-beam::before {
        content: '';
        position: absolute;
        left: 0; top: 0; bottom: 0;
        width: 4px;
        background: linear-gradient(180deg, #f093fb, #f5576c);
        border-radius: 4px 0 0 4px;
    }

    .card-method {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 0.6rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }
    .card-method-greedy { color: #818cf8; }
    .card-method-beam { color: #f0abfc; }

    .card-caption {
        font-size: 1.15rem;
        font-weight: 400;
        color: #f1f5f9;
        line-height: 1.7;
        font-style: italic;
    }
    .card-caption::before { content: '"'; font-size: 1.4rem; color: rgba(255,255,255,0.2); margin-right: 2px; }
    .card-caption::after  { content: '"'; font-size: 1.4rem; color: rgba(255,255,255,0.2); margin-left: 2px; }

    /* ── Empty state ── */
    .empty-state {
        text-align: center;
        padding: 4rem 2rem;
        color: #64748b;
    }
    .empty-state .icon {
        font-size: 4rem;
        margin-bottom: 1rem;
        opacity: 0.5;
        animation: float 3s ease-in-out infinite;
    }
    @keyframes float {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-10px); }
    }
    .empty-state p {
        font-size: 1.05rem;
        color: #94a3b8;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #13112b 0%, #1a1a3e 100%) !important;
        border-right: 1px solid rgba(139, 92, 246, 0.15);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 2rem !important;
    }

    .sidebar-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 1.2rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .model-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.06);
        margin-bottom: 1.5rem;
    }
    .model-table th {
        background: rgba(139, 92, 246, 0.12);
        color: #c4b5fd;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        padding: 0.75rem 1rem;
        text-align: left;
        font-weight: 700;
    }
    .model-table td {
        background: rgba(255,255,255,0.02);
        color: #cbd5e1;
        font-size: 0.85rem;
        padding: 0.65rem 1rem;
        border-top: 1px solid rgba(255,255,255,0.04);
    }
    .model-table tr:hover td {
        background: rgba(139, 92, 246, 0.06);
    }

    .arch-flow {
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 1.5rem;
    }
    .arch-flow .flow-item {
        display: inline-block;
        padding: 0.35rem 0.8rem;
        border-radius: 8px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 0.15rem;
    }
    .arch-flow .flow-arrow {
        color: #64748b;
        font-size: 0.9rem;
        margin: 0 0.15rem;
    }
    .flow-img    { background: rgba(59,130,246,0.15); color: #93c5fd; }
    .flow-enc    { background: rgba(16,185,129,0.15); color: #6ee7b7; }
    .flow-lstm   { background: rgba(139,92,246,0.15); color: #c4b5fd; }
    .flow-cap    { background: rgba(251,146,60,0.15); color: #fdba74; }

    .sidebar-footer {
        padding: 1rem 0;
        text-align: center;
        border-top: 1px solid rgba(255,255,255,0.06);
        margin-top: 1.5rem;
    }
    .sidebar-footer p {
        color: #475569;
        font-size: 0.75rem;
        margin: 0;
    }

    /* ── Spinner override ── */
    .stSpinner > div {
        border-color: #667eea !important;
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(139,92,246,0.3); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(139,92,246,0.5); }
</style>
""", unsafe_allow_html=True)


# ─── Model Definitions ──────────────────────────────────────────────────────

class Encoder(nn.Module):
    def __init__(self, feature_dim=2048, hidden_size=512):
        super().__init__()
        self.fc = nn.Linear(feature_dim, hidden_size)
        self.bn = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, features):
        return self.dropout(self.relu(self.bn(self.fc(features))))


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_size=512, hidden_size=512, num_layers=1, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.dropout_emb = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc_out = nn.Linear(hidden_size, vocab_size)
        self.dropout_out = nn.Dropout(dropout)

    def forward(self, captions, hidden, cell):
        embeds = self.dropout_emb(self.embedding(captions))
        output, (hidden, cell) = self.lstm(embeds, (hidden, cell))
        return self.fc_out(self.dropout_out(output)), hidden, cell


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, num_layers=1, hidden_size=512):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.num_layers = num_layers
        self.hidden_size = hidden_size

    def forward(self, features, captions):
        enc_out = self.encoder(features)
        hidden = enc_out.unsqueeze(0).repeat(self.num_layers, 1, 1)
        cell = torch.zeros_like(hidden)
        logits, _, _ = self.decoder(captions, hidden, cell)
        return logits


# ─── Inference Functions ─────────────────────────────────────────────────────

def greedy_search(model, feature, vocab, idx2word, max_len=50, device="cpu"):
    model.eval()
    feature = feature.unsqueeze(0).to(device)
    enc_out = model.encoder(feature)
    hidden = enc_out.unsqueeze(0).repeat(model.num_layers, 1, 1)
    cell = torch.zeros_like(hidden)
    word_idx = vocab["<start>"]
    result = []
    for _ in range(max_len):
        inp = torch.tensor([[word_idx]], device=device)
        logits, hidden, cell = model.decoder(inp, hidden, cell)
        word_idx = logits.argmax(dim=-1).item()
        if word_idx == vocab["<end>"]:
            break
        if idx2word.get(word_idx, "<unk>") != "<unk>":
            result.append(idx2word[word_idx])
    return " ".join(result)


def beam_search(model, feature, vocab, idx2word, beam_width=5, max_len=50, device="cpu"):
    model.eval()
    feature = feature.unsqueeze(0).to(device)
    enc_out = model.encoder(feature)
    hidden = enc_out.unsqueeze(0).repeat(model.num_layers, 1, 1)
    cell = torch.zeros_like(hidden)
    beams = [(0.0, [vocab["<start>"]], hidden, cell)]
    completed = []

    for _ in range(max_len):
        new_beams = []
        for log_prob, seq, h, c in beams:
            last_word = torch.tensor([[seq[-1]]], device=device)
            logits, h_new, c_new = model.decoder(last_word, h, c)
            log_probs = torch.log_softmax(logits.squeeze(1), dim=-1)
            topk_probs, topk_ids = log_probs.topk(beam_width)
            for i in range(beam_width):
                nw = topk_ids[0, i].item()
                nlp = log_prob + topk_probs[0, i].item()
                ns = seq + [nw]
                if nw == vocab["<end>"]:
                    completed.append((nlp, ns))
                else:
                    new_beams.append((nlp, ns, h_new.clone(), c_new.clone()))
        if not new_beams:
            break
        new_beams.sort(key=lambda x: x[0], reverse=True)
        beams = new_beams[:beam_width]

    if not completed:
        completed = [(b[0], b[1]) for b in beams]
    completed.sort(key=lambda x: x[0], reverse=True)
    words = [
        idx2word.get(w, "<unk>") for w in completed[0][1]
        if w not in (vocab["<start>"], vocab["<end>"], vocab["<pad>"])
    ]
    return " ".join(words)


# ─── Load Model ──────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    device = torch.device("cpu")

    vocab_path = os.path.join(BASE_DIR, "vocab.pkl")
    model_path = os.path.join(BASE_DIR, "seq2seq_best.pth")

    with open(vocab_path, "rb") as f:
        vd = pickle.load(f)
    vocab, idx2word = vd["vocab"], vd["idx2word"]

    encoder = Encoder(2048, 512)
    decoder = Decoder(len(vocab), 512, 512, 1, 0.5)
    mdl = Seq2Seq(encoder, decoder, 1, 512)
    mdl.load_state_dict(torch.load(model_path, map_location=device))
    mdl.eval()

    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet = nn.Sequential(*list(resnet.children())[:-1])
    resnet.eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return mdl, resnet, vocab, idx2word, tf, device


model, resnet, vocab, idx2word, transform, device = load_model()


# ─── Header ──────────────────────────────────────────────────────────────────

st.markdown('<div class="hero-title">🧠 Neural Storyteller</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Transform any image into words — powered by deep learning</div>',
    unsafe_allow_html=True,
)
st.markdown("""
<div class="badge-row">
    <span class="tech-badge badge-encoder">🔬 ResNet-50 Encoder</span>
    <span class="tech-badge badge-decoder">⚡ LSTM Decoder</span>
    <span class="tech-badge badge-dataset">📊 Flickr30k Trained</span>
</div>
""", unsafe_allow_html=True)
st.markdown('<div class="glass-divider"></div>', unsafe_allow_html=True)


# ─── Upload & Caption ────────────────────────────────────────────────────────

uploaded = st.file_uploader(
    "📤  Drop an image here or click to browse",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="visible",
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")

    # Center the image with a glass frame
    col_l, col_img, col_r = st.columns([1, 2.5, 1])
    with col_img:
        st.markdown('<div class="image-frame">', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Generate captions
    with st.spinner("🔮 Analyzing image and generating captions..."):
        img_t = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = resnet(img_t).view(1, -1).squeeze(0)
        gc = greedy_search(model, feat, vocab, idx2word, device=device)
        bc = beam_search(model, feat, vocab, idx2word, beam_width=5, device=device)

    # Caption results
    st.markdown('<div class="glass-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="caption-section-title">✨ Generated Captions</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
        <div class="caption-card card-greedy">
            <div class="card-method card-method-greedy">🎯 Greedy Search</div>
            <div class="card-caption">{gc}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="caption-card card-beam">
            <div class="card-method card-method-beam">🔍 Beam Search (k=5)</div>
            <div class="card-caption">{bc}</div>
        </div>
        """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div class="empty-state">
        <div class="icon">📸</div>
        <p>Upload an image above to generate AI-powered captions</p>
    </div>
    """, unsafe_allow_html=True)


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="sidebar-title">🏗️ Architecture</div>', unsafe_allow_html=True)

    # Architecture flow
    st.markdown("""
    <div class="arch-flow">
        <span class="flow-item flow-img">🖼️ Image</span>
        <span class="flow-arrow">→</span>
        <span class="flow-item flow-enc">ResNet-50</span>
        <span class="flow-arrow">→</span>
        <span class="flow-item flow-lstm">LSTM</span>
        <span class="flow-arrow">→</span>
        <span class="flow-item flow-cap">📝 Caption</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-title">📋 Model Details</div>', unsafe_allow_html=True)

    st.markdown("""
    <table class="model-table">
        <thead>
            <tr><th>Component</th><th>Specification</th></tr>
        </thead>
        <tbody>
            <tr><td>🔬 Encoder</td><td>ResNet-50 → FC(2048, 512)</td></tr>
            <tr><td>⚡ Decoder</td><td>LSTM · 512 hidden units</td></tr>
            <tr><td>📊 Dataset</td><td>Flickr30k</td></tr>
            <tr><td>📚 Vocabulary</td><td>~5K words</td></tr>
            <tr><td>🧮 Embedding</td><td>512-dim</td></tr>
            <tr><td>🎯 Search</td><td>Greedy + Beam (k=5)</td></tr>
        </tbody>
    </table>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-footer">
        <p>Neural Storyteller · Seq2Seq Image Captioning</p>
    </div>
    """, unsafe_allow_html=True)
