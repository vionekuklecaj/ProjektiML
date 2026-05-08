import io
import os
import torch
import gdown
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from sod_model import UNetSOD



IMAGE_SIZE = 224
MODEL_PATH = "checkpoints/model_epoch_20.pth"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_EPOCH_10_ID = "12Bqxs8QY9_Jv4_tNRdgymbmcbSUD5Oq-"
MODEL_EPOCH_20_ID = "1L2HOyi7QOG8rLawCj4Z8oerm9XoNMNNM"

def download_checkpoints():
    os.makedirs("checkpoints", exist_ok=True)

    if not os.path.exists("checkpoints/model_epoch_10.pth"):
        st.toast("Downloading model_epoch_10.pth from Google Drive...")
        gdown.download(
            f"https://drive.google.com/uc?id={MODEL_EPOCH_10_ID}",
            "checkpoints/model_epoch_10.pth",
            quiet=False
        )

    if not os.path.exists("checkpoints/model_epoch_20.pth"):
        st.toast("Downloading model_epoch_20.pth from Google Drive...")
        gdown.download(
            f"https://drive.google.com/uc?id={MODEL_EPOCH_20_ID}",
            "checkpoints/model_epoch_20.pth",
            quiet=False
        )

download_checkpoints()


st.set_page_config(page_title="Vione's SOD Demo", layout="wide")



st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Nunito:wght@300;400;600;700&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Nunito', sans-serif !important;
        background-color: #fff0f5 !important;
        color: #5c2d42 !important;
    }

    section[data-testid="stSidebar"] { display: none !important; }

    header[data-testid="stHeader"] {
        background-color: #ffe4ef !important;
    }

    [data-testid="stMetric"] {
        background: #fff5f8 !important;
        border: 1.5px solid #f8bbd0 !important;
        border-radius: 12px !important;
        padding: 1rem !important;
    }

    [data-testid="stMetricLabel"] p {
        color: #c2185b !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
    }

    [data-testid="stMetricValue"] {
        color: #880e4f !important;
        font-size: 1.4rem !important;
        font-weight: 700 !important;
    }

    [data-testid="stCaptionContainer"] p,
    .stCaption p {
        color: #ad1457 !important;
        font-weight: 700 !important;
        letter-spacing: 0.08em !important;
        font-size: 0.75rem !important;
    }

    p, .stMarkdown p {
        color: #5c2d42 !important;
    }

    [data-testid="stSlider"] label p {
        color: #5c2d42 !important;
        font-weight: 600 !important;
    }

    [data-baseweb="slider"] [data-testid="stTickBarMin"],
    [data-baseweb="slider"] [data-testid="stTickBarMax"] {
        color: #c2185b !important;
    }

    [data-testid="stAlert"] {
        background: #fce4ec !important;
        color: #880e4f !important;
        border: 1px solid #f8bbd0 !important;
        border-radius: 10px !important;
    }

    [data-testid="stFileUploader"] {
        background: #fff5f8 !important;
        border: 2px dashed #f48fb1 !important;
        border-radius: 14px !important;
    }

    [data-testid="stFileUploader"] label p {
        color: #5c2d42 !important;
    }

    .stButton > button, .stDownloadButton > button {
        background: #f48fb1 !important;
        color: white !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        width: 100% !important;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        background: #e91e8c !important;
        color: white !important;
    }

    hr { border-color: #f8bbd0 !important; }
</style>
""", unsafe_allow_html=True)



st.markdown("<h1 style='color:#880e4f;'>Vione's SOD Demo</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#ad1457;'>Detect salient objects in any image using a trained U-Net model.</p>", unsafe_allow_html=True)
st.markdown("---")


st.caption("BASELINE MODEL METRICS")
m1, m2, m3, m4 = st.columns(4)
m1.metric("MAE", "0.0935")
m2.metric("F1",  "0.7158")
m3.metric("IoU", "0.5574")
m4.metric("Acc", "0.9134")
st.markdown("---")


st.caption("SETTINGS")
threshold = st.slider("Detection Threshold", 0.1, 0.9, 0.5, 0.05,
                      help="Higher = only very salient regions. Lower = more area detected.")
st.markdown("---")


st.caption("UPLOAD IMAGE")
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])



@st.cache_resource
def load_model():
    net = UNetSOD().to(DEVICE)
    net.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    net.eval()
    return net



if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std =[0.229, 0.224, 0.225]),
    ])

    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with st.spinner("Running model..."):
        net = load_model()
        with torch.no_grad():
            output = net(tensor)

    pred = output.squeeze().cpu().numpy()
    mask = (pred > threshold).astype(np.uint8) * 255

    image_resized = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    mask_img      = Image.fromarray(mask)

    fig, ax = plt.subplots(figsize=(3, 3))
    fig.patch.set_facecolor("#fff5f8")
    ax.imshow(pred, cmap="RdPu", vmin=0, vmax=1)
    ax.axis("off")
    plt.tight_layout(pad=0)

    st.markdown("---")
    st.caption("RESULTS")

    col1, col2, col3 = st.columns(3)
    col1.image(image_resized, caption="Input Image",  use_container_width=True)
    col2.image(mask_img,      caption="Binary Mask",  use_container_width=True)
    col3.pyplot(fig,          use_container_width=True)
    col3.caption("Saliency Heatmap")
    plt.close()

    st.markdown("---")
    st.caption("INFERENCE STATS")

    s1, s2, s3 = st.columns(3)
    s1.metric("Salient Area",   f"{(mask > 0).mean() * 100:.1f}%")
    s2.metric("Max Confidence", f"{pred.max():.3f}")
    s3.metric("Mean Saliency",  f"{pred.mean():.3f}")

    st.markdown("---")
    st.caption("DOWNLOAD")

    buf = io.BytesIO()
    mask_img.save(buf, format="PNG")
    buf.seek(0)
    st.download_button("Download Mask", buf.getvalue(), "mask.png", "image/png")

else:
    st.info("Upload a JPG or PNG image above to get started.")
