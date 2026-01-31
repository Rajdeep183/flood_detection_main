
import os, io, json, warnings, hashlib, time
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from PIL import Image
from dotenv import load_dotenv
from rasterio.io import MemoryFile
import rasterio
from rasterio.warp import transform as rio_transform
from rasterio.crs import CRS
from skimage.morphology import remove_small_objects, remove_small_holes
from skimage.filters import threshold_otsu
from sentence_transformers import SentenceTransformer
import torch, open_clip, kagglehub
from openai import OpenAI
from geopy.geocoders import Nominatim

# --- Extra imports for experiments ---
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_grad_enabled(False)

# ---------- CONFIG ----------
load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_KEY) if OPENAI_KEY else None
MODEL = "gpt-4o-mini"
sns.set_theme(style="whitegrid")

st.set_page_config(page_title="Flood Detection", layout="wide")
st.title("🌊 Flood Detection and Risk Analysis")

DEFAULT_NDMI_THRESHOLD = 0.4
DEFAULT_AWEI_THRESHOLD = 0.5
SMALL_OBJECT_THRESHOLD = 64
SMALL_HOLE_THRESHOLD = 64
CACHE_DIR = os.path.expanduser("~/.cache/flood_rag_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# --- Paths for experiments (SEN12-FLOOD + optional models) ---
SEN12_FLOOD_ROOT = os.getenv("SEN12_FLOOD_ROOT", "/path/to/SEN12-FLOOD")
UNET_MODEL_PATH = os.getenv("UNET_MODEL_PATH", "")
DEEPLAB_MODEL_PATH = os.getenv("DEEPLAB_MODEL_PATH", "")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- HELPERS ----------
def norm01(x):
    mn, mx = np.nanmin(x), np.nanmax(x)
    return np.zeros_like(x) if mx - mn < 1e-9 else (x - mn) / (mx - mn)

def _band(a, i):
    return a[i] if i < a.shape[0] else np.zeros_like(a[0])

def file_hash(path):
    h = hashlib.sha256()
    for root, _, files in os.walk(path):
        for f in sorted(files)[:30]:
            h.update(f.encode())
    return h.hexdigest()[:16]

def get_location_from_meta(meta):
    """Extract centroid lat/lon from GeoTIFF metadata and reverse geocode."""
    try:
        transform = meta.get("transform")
        crs = meta.get("crs")
        width, height = meta["width"], meta["height"]
        if transform is None or crs is None:
            return None, None, None

        center_x = transform[2] + transform[0] * width / 2
        center_y = transform[5] + transform[4] * height / 2

        lon, lat = rio_transform(CRS.from_user_input(crs), CRS.from_epsg(4326), [center_x], [center_y])
        lat, lon = lat[0], lon[0]

        geolocator = Nominatim(user_agent="flood_location_lookup", timeout=10)
        location = geolocator.reverse((lat, lon), language="en", exactly_one=True)
        address = location.address if location else "Unknown location"
        return lat, lon, address
    except Exception:
        return None, None, None

# ---------- MODELS ----------
@st.cache_resource
def init_models():
    txt = SentenceTransformer("all-MiniLM-L6-v2")
    clip_model, _, clip_pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    return txt, (clip_model.to("cpu"), clip_pre)

txt_embed, (clip_model, clip_pre) = init_models()

# ---------- COSINE SAFE FIX ----------
def cosine(a, b):
    if b is None or len(b.shape) != 2 or b.shape[0] == 0:
        return np.zeros(1)
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    if a.shape[-1] != b.shape[-1]:
        min_dim = min(a.shape[-1], b.shape[-1])
        a = a[:min_dim]
        b = b[:, :min_dim]
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return np.dot(b, a)

# ---------- RAG LOADING (Kaggle HLS) ----------
@st.cache_resource
def load_rag():
    # --- NO STREAMLIT ELEMENTS INSIDE A CACHED FUNCTION ---
    try:
        path = kagglehub.dataset_download("tallspecsguy/hls-flood-dataset")
        print(f"Dataset loaded: {path}")  # console logging
    except Exception as e:
        print(f"⚠️ Could not load dataset: {e}")
        return [], np.zeros((0, 512))

    cache_id = file_hash(path)
    cache_file = os.path.join(CACHE_DIR, f"rag_cache_{cache_id}.npz")

    if os.path.exists(cache_file):
        data = np.load(cache_file, allow_pickle=True)
        docs, embs = data["docs"].tolist(), data["embs"]
        print(f"⚡ Loaded cached embeddings ({len(embs)} items)")
        return docs, embs

    docs, embs = [], []
    print("🧠 Building RAG embeddings (first-time setup)...")
    t0 = time.time()
    for root, _, files in os.walk(path):
        for f in files:
            fpath = os.path.join(root, f)
            try:
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    im = Image.open(fpath).convert("RGB")
                elif f.lower().endswith((".tif", ".tiff")):
                    with rasterio.open(fpath) as src:
                        arr = src.read()
                        if arr.shape[0] >= 3:
                            arr = np.transpose(arr[:3], (1, 2, 0))
                            im = Image.fromarray((norm01(arr) * 255).astype(np.uint8))
                        else:
                            continue
                else:
                    continue
                with torch.no_grad():
                    v = clip_model.encode_image(clip_pre(im).unsqueeze(0))
                    v = (v / v.norm(dim=-1, keepdim=True)).cpu().numpy()[0]
                docs.append({"path": fpath, "caption": f"Flood image from {f}"})
                embs.append(v)
            except Exception:
                continue

    if len(embs) == 0:
        print("⚠️ No flood images found in dataset.")
        return [], np.zeros((0, 512))

    embs = np.stack(embs)
    np.savez(cache_file, docs=docs, embs=embs)
    print(f"✅ Cached {len(embs)} embeddings in {time.time() - t0:.1f}s")
    return docs, embs

# --- Call RAG loading early so it's ready ---
with st.spinner("Loading AI models and flood data..."):
    rag_docs, rag_embs = load_rag()

if len(rag_embs) == 0:
    st.warning("⚠️ RAG dataset could not be loaded. AI Reasoning may be limited.")

def multimodal_rag_query(q, img=None):
    if rag_embs is None or len(rag_embs.shape) != 2 or rag_embs.shape[0] == 0:
        return "No RAG context available.", []
    sims = np.zeros(rag_embs.shape[0])
    if q:
        t_emb = txt_embed.encode([q], normalize_embeddings=True)[0]
        sims += 0.6 * cosine(t_emb, rag_embs)
    if img is not None:
        try:
            if img.ndim == 3 and img.shape[0] == 3:
                im = Image.fromarray((np.transpose(img * 255, (1, 2, 0))).astype(np.uint8))
            else:
                im = Image.fromarray((img * 255).astype(np.uint8))
            with torch.no_grad():
                v = clip_model.encode_image(clip_pre(im).unsqueeze(0))
                v = (v / v.norm(dim=-1, keepdim=True)).cpu().numpy()[0]
            sims += 0.4 * cosine(v, rag_embs)
        except Exception:
            pass
    if np.all(sims == 0):
        return "No relevant flood images found.", []

    top = np.argsort(-sims)[:3]
    top_docs = [rag_docs[i] for i in top if i < len(rag_docs)]
    context_str = "\n".join(doc["caption"] for doc in top_docs)
    image_paths = [doc["path"] for doc in top_docs]
    return context_str, image_paths

# ---------- IMAGE + GEO PROCESS ----------
def load_image_any(f):
    data = f.read()
    meta = {}
    try:
        with MemoryFile(data) as mem:
            with mem.open() as ds:
                arr, meta = ds.read().astype(np.float32), ds.meta
    except Exception:
        im = Image.open(io.BytesIO(data)).convert("RGB")
        arr = np.transpose(np.array(im), (2, 0, 1)).astype(np.float32)
        meta = {"transform": None, "crs": None, "width": arr.shape[2], "height": arr.shape[1]}
    for b in range(arr.shape[0]):
        v = arr[b]
        lo, hi = np.percentile(v, 1), np.percentile(v, 99)
        arr[b] = np.clip((v - lo) / (hi - lo + 1e-9), 0, 1)
    return arr, meta

def compute_indices(a):
    R, G, B = _band(a, 0), _band(a, 1), _band(a, 2)
    NIR, SWIR1, SWIR2 = _band(a, 3), _band(a, 4), _band(a, 5)
    eps = 1e-6
    NDWI = (G - NIR) / (G + NIR + eps)
    MNDWI = (G - SWIR1) / (G + SWIR1 + eps)
    NDMI = (NIR - SWIR1) / (NIR + SWIR1 + eps)
    swir2_eff = SWIR2 if np.any(SWIR2) else SWIR1
    AWEI = 4 * (G - SWIR1) - (0.25 * NIR + 2.75 * swir2_eff)
    AWEI = 2 * norm01(AWEI) - 1
    RGB = np.stack([R, G, B], -1)
    return {"NDWI": NDWI, "MNDWI": MNDWI, "NDMI": NDMI, "AWEI": AWEI, "RGB": RGB}

def flood_mask(idx, thr, ndmi, awei, ndmi_thr, awei_thr):
    raw = idx > thr
    mask = raw & (ndmi < ndmi_thr) & (awei < awei_thr)
    mask = remove_small_objects(mask, SMALL_OBJECT_THRESHOLD)
    mask = remove_small_holes(mask, SMALL_HOLE_THRESHOLD)
    return mask.astype(np.uint8)

def overlay(rgb, m):
    o = rgb.copy()
    r = np.zeros_like(rgb)
    r[..., 0] = 1
    return np.clip(np.where(m[..., None].astype(bool), r * 0.9 + o * 0.4, o), 0, 1)

@st.cache_data(show_spinner="Analyzing flood image...")
def run_analysis(uploaded_file, ndmi_thr, awei_thr):
    uploaded_file.seek(0)
    arr, meta = load_image_any(uploaded_file)
    lat, lon, address = get_location_from_meta(meta)
    idxs = compute_indices(arr)
    thr = float(2 * ((threshold_otsu(idxs["NDWI"]) - idxs["NDWI"].min()) /
                     (idxs["NDWI"].max() - idxs["NDWI"].min() + 1e-9)) - 1)
    mask = flood_mask(idxs["NDWI"], thr, idxs["NDMI"], idxs["AWEI"], ndmi_thr, awei_thr)
    overlay_img = overlay(idxs["RGB"], mask)
    flood_pct = 100 * (mask.sum() / (mask.size + 1e-9))
    risk = float(np.tanh(3 * (mask.sum() / (mask.size + 1e-9))))

    rag_ctx, rag_img_paths = multimodal_rag_query("Flood pattern similarity", arr)
    return arr, idxs, thr, mask, overlay_img, flood_pct, risk, rag_ctx, rag_img_paths, lat, lon, address

# ---------- METRICS & EXPERIMENT HELPERS (SEN12-FLOOD) ----------
def compute_binary_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray):
    pred = (pred_mask > 0).astype(np.uint8)
    gt = (gt_mask > 0).astype(np.uint8)

    tp = np.logical_and(pred == 1, gt == 1).sum()
    fp = np.logical_and(pred == 1, gt == 0).sum()
    fn = np.logical_and(pred == 0, gt == 1).sum()
    tn = np.logical_and(pred == 0, gt == 0).sum()

    iou = tp / (tp + fp + fn + 1e-9)
    f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)

    return {
        "IoU": float(iou),
        "F1": float(f1),
        "Precision": float(precision),
        "Recall": float(recall),
        "Accuracy": float(acc),
    }

def load_multiband_image_path(path):
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)  # [C,H,W]
    for b in range(arr.shape[0]):
        v = arr[b]
        lo, hi = np.percentile(v, 1), np.percentile(v, 99)
        arr[b] = np.clip((v - lo) / (hi - lo + 1e-9), 0, 1)
    return arr

def load_gt_mask_path(path, shape_hw):
    if path.lower().endswith((".tif", ".tiff")):
        with rasterio.open(path) as src:
            m = src.read(1)
    else:
        m = np.array(Image.open(path).convert("L"))
    m = (m > 0).astype(np.uint8)
    if m.shape != shape_hw:
        m = np.array(Image.fromarray(m).resize(shape_hw[::-1], resample=Image.NEAREST))
        m = (m > 0).astype(np.uint8)
    return m

def flood_mask_configurable(
    idxs,
    use_ndmi_filter=True,
    use_awei_filter=True,
    use_morphology=True,
    use_otsu=True,
    fixed_ndwi_thr=0.3,
    ndmi_thr=0.4,
    awei_thr=0.5,
    min_obj=64,
    min_hole=64,
):
    ndwi = idxs["NDWI"]
    ndmi = idxs["NDMI"]
    awei = idxs["AWEI"]

    if use_otsu:
        thr = float(2 * ((threshold_otsu(ndwi) - ndwi.min()) /
                         (ndwi.max() - ndwi.min() + 1e-9)) - 1)
    else:
        thr = fixed_ndwi_thr

    raw = ndwi > thr
    if use_ndmi_filter:
        raw = raw & (ndmi < ndmi_thr)
    if use_awei_filter:
        raw = raw & (awei < awei_thr)

    mask = raw
    if use_morphology:
        mask = remove_small_objects(mask, min_obj)
        mask = remove_small_holes(mask, min_hole)

    return mask.astype(np.uint8), thr

def method_proposed(idxs, ndmi_thr=0.4, awei_thr=0.5):
    return flood_mask_configurable(
        idxs,
        use_ndmi_filter=True,
        use_awei_filter=True,
        use_morphology=True,
        use_otsu=True,
        fixed_ndwi_thr=0.3,
        ndmi_thr=ndmi_thr,
        awei_thr=awei_thr,
    )

def method_ndwi_only(idxs, thr=0.3):
    ndwi = idxs["NDWI"]
    mask = (ndwi > thr).astype(np.uint8)
    return mask, thr

def method_ndwi_ndmi(idxs, ndmi_thr=0.4, thr=0.3):
    ndwi = idxs["NDWI"]
    ndmi = idxs["NDMI"]
    mask = (ndwi > thr) & (ndmi < ndmi_thr)
    return mask.astype(np.uint8), thr

def method_no_ndmi(idxs, ndmi_thr=0.4, awei_thr=0.5):
    return flood_mask_configurable(
        idxs,
        use_ndmi_filter=False,
        use_awei_filter=True,
        use_morphology=True,
        use_otsu=True,
        ndmi_thr=ndmi_thr,
        awei_thr=awei_thr,
    )

def method_no_awei(idxs, ndmi_thr=0.4, awei_thr=0.5):
    return flood_mask_configurable(
        idxs,
        use_ndmi_filter=True,
        use_awei_filter=False,
        use_morphology=True,
        use_otsu=True,
        ndmi_thr=ndmi_thr,
        awei_thr=awei_thr,
    )

def method_no_morphology(idxs, ndmi_thr=0.4, awei_thr=0.5):
    return flood_mask_configurable(
        idxs,
        use_ndmi_filter=True,
        use_awei_filter=True,
        use_morphology=False,
        use_otsu=True,
        ndmi_thr=ndmi_thr,
        awei_thr=awei_thr,
    )

def method_fixed_threshold(idxs, ndmi_thr=0.4, awei_thr=0.5, fixed_thr=0.3):
    return flood_mask_configurable(
        idxs,
        use_ndmi_filter=True,
        use_awei_filter=True,
        use_morphology=True,
        use_otsu=False,
        fixed_ndwi_thr=fixed_thr,
        ndmi_thr=ndmi_thr,
        awei_thr=awei_thr,
    )

# ---------- RANDOM FOREST BASELINE ----------
def build_rf_dataset(image_mask_pairs, max_pixels_per_image=5000):
    feats_list = []
    labels_list = []
    for img_path, mask_path in image_mask_pairs:
        arr = load_multiband_image_path(img_path)  # [C,H,W]
        H, W = arr.shape[1], arr.shape[2]
        gt = load_gt_mask_path(mask_path, (H, W))  # [H,W]

        idxs = compute_indices(arr)

        NDWI = idxs["NDWI"].ravel()
        MNDWI = idxs["MNDWI"].ravel()
        NDMI = idxs["NDMI"].ravel()
        AWEI = idxs["AWEI"].ravel()
        R = arr[0].ravel()
        G = arr[1].ravel()
        B = arr[2].ravel()

        X = np.stack([NDWI, MNDWI, NDMI, AWEI, R, G, B], axis=1)
        y = gt.ravel()

        if len(y) > max_pixels_per_image:
            idx = np.random.choice(len(y), max_pixels_per_image, replace=False)
            X = X[idx]
            y = y[idx]

        feats_list.append(X)
        labels_list.append(y)

    X_all = np.concatenate(feats_list, axis=0)
    y_all = np.concatenate(labels_list, axis=0)
    return X_all, y_all

@st.cache_resource
def train_rf_baseline(image_mask_pairs):
    if len(image_mask_pairs) == 0:
        return None
    X, y = build_rf_dataset(image_mask_pairs)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        n_jobs=-1,
        class_weight="balanced",
        random_state=42,
    )
    rf.fit(X_train, y_train)
    print("RF train acc:", rf.score(X_train, y_train))
    print("RF val acc:", rf.score(X_val, y_val))
    return rf

def rf_predict_mask(rf: RandomForestClassifier, arr):
    idxs = compute_indices(arr)
    H, W = idxs["NDWI"].shape

    NDWI = idxs["NDWI"].ravel()
    MNDWI = idxs["MNDWI"].ravel()
    NDMI = idxs["NDMI"].ravel()
    AWEI = idxs["AWEI"].ravel()
    R = arr[0].ravel()
    G = arr[1].ravel()
    B = arr[2].ravel()

    X = np.stack([NDWI, MNDWI, NDMI, AWEI, R, G, B], axis=1)
    y_pred = rf.predict(X)
    mask = y_pred.reshape(H, W).astype(np.uint8)
    return mask

# ---------- UNet & DeepLabv3+ (OPTIONAL) ----------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class UNetSmall(nn.Module):
    def __init__(self, in_ch=4, out_ch=1):
        super().__init__()
        self.down1 = DoubleConv(in_ch, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(128, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv1 = DoubleConv(64, 32)

        self.out_conv = nn.Conv2d(32, out_ch, 1)

    def forward(self, x):
        c1 = self.down1(x)
        p1 = self.pool1(c1)
        c2 = self.down2(p1)
        p2 = self.pool2(c2)
        c3 = self.down3(p2)
        p3 = self.pool3(c3)

        bn = self.bottleneck(p3)

        u3 = self.up3(bn)
        u3 = torch.cat([u3, c3], dim=1)
        c3 = self.conv3(u3)
        u2 = self.up2(c3)
        u2 = torch.cat([u2, c2], dim=1)
        c2 = self.conv2(u2)
        u1 = self.up1(c2)
        u1 = torch.cat([u1, c1], dim=1)
        c1 = self.conv1(u1)

        logits = self.out_conv(c1)
        return logits

def create_deeplab_model(num_classes=1):
    model = deeplabv3_resnet50(weights=None, num_classes=num_classes)
    return model

@st.cache_resource
def load_trained_segmentation_models():
    unet_model = None
    deeplab_model = None

    if UNET_MODEL_PATH and os.path.exists(UNET_MODEL_PATH):
        unet_model = UNetSmall(in_ch=4, out_ch=1)
        unet_model.load_state_dict(torch.load(UNET_MODEL_PATH, map_location="cpu"))
        unet_model.to(DEVICE).eval()

    if DEEPLAB_MODEL_PATH and os.path.exists(DEEPLAB_MODEL_PATH):
        deeplab_model = create_deeplab_model(num_classes=1)
        deeplab_model.load_state_dict(torch.load(DEEPLAB_MODEL_PATH, map_location="cpu"))
        deeplab_model.to(DEVICE).eval()

    return unet_model, deeplab_model

# ---------- SEN12-FLOOD DATA DISCOVERY ----------
# =====================================================================
# ===================== SEN12-FLOOD LOADING SECTION ====================
# =====================================================================

import kagglehub

# ---------- SEN12-FLOOD LOAD VIA KAGGLEHUB ----------
@st.cache_resource
def load_sen12_flood():
    """
    Downloads the SEN12-FLOOD dataset using KaggleHub.
    Dataset: https://www.kaggle.com/datasets/virajkadam/sen12flood
    """
    try:
        path = kagglehub.dataset_download("virajkadam/sen12flood")
        print("SEN12-FLOOD dataset downloaded to:", path)
        return path
    except Exception as e:
        print("❌ Failed to download SEN12-FLOOD:", e)
        return None

SEN12_FLOOD_ROOT = load_sen12_flood()


# ---------- DISCOVER IMAGE/MASK PAIRS ----------
@st.cache_data
def discover_sen12_pairs(root_dir, max_pairs=30):
    """
    Auto-discovers Sentinel-2 images + masks from the KaggleHub SEN12-FLOOD dataset.

    Dataset structure looks like:
      Flood/
        Train/
          S1/images
          S2/images
          Masks/
        Valid/
        Test/

    We use S2 multispectral images since they contain RGB + NIR + SWIR bands.
    """

    if root_dir is None:
        return []

    pairs = []

    for root, dirs, files in os.walk(root_dir):
        # We only want Sentinel-2 (S2) multispectral images
        if "S2" in root and "images" in root:
            for f in files:
                if not f.lower().endswith((".tif", ".tiff")):
                    continue

                img_path = os.path.join(root, f)

                # Try matching mask filename based on folder structure
                base = os.path.splitext(f)[0]

                # Expected mask locations
                mask_base = root.replace("/S2/images", "/Masks")

                mask_path = os.path.join(mask_base, f)
                mask_png = os.path.join(mask_base, base + ".png")
                mask_jpg = os.path.join(mask_base, base + ".jpg")

                # Find actual mask file
                if os.path.exists(mask_path):
                    mpath = mask_path
                elif os.path.exists(mask_png):
                    mpath = mask_png
                elif os.path.exists(mask_jpg):
                    mpath = mask_jpg
                else:
                    continue

                pairs.append((img_path, mpath))

                if len(pairs) >= max_pairs:
                    return pairs

    return pairs

# ---------- UI ----------
with st.sidebar:
    st.header("Analysis Settings")
    ndmi_thr = st.slider("NDMI Threshold (Vegetation Filter)", -1.0, 1.0, DEFAULT_NDMI_THRESHOLD, 0.05)
    awei_thr = st.slider("AWEI Threshold (Shadow Filter)", -1.0, 1.0, DEFAULT_AWEI_THRESHOLD, 0.05)

    st.divider()

    st.header("Upload Image")
    uploaded = st.file_uploader("Upload Satellite Image (GeoTIFF, JPG, PNG)", label_visibility="collapsed")

# --- DEFINE TABS ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Analysis Summary", "Export Report", "AI Reasoning Chat", "Methodology", "Feature Analytics",
    "Model Experiments (SEN12-FLOOD)"
])

# --- Tab 1 ---
with tab1:
    if not uploaded:
        st.info("Please upload an image via the sidebar to begin flood analysis.")
    else:
        arr, idxs, thr, mask, overlay_img, flood_pct, risk, rag_ctx, rag_img_paths, lat, lon, address = run_analysis(uploaded, ndmi_thr, awei_thr)

        st.subheader("Detected Flood Summary")
        col1, col2, col3 = st.columns(3)
        col1.metric("Flooded Area", f"{flood_pct:.2f}%")
        col2.metric("Risk Score", f"{risk:.2f}")
        col3.metric("NDWI Threshold (Otsu)", f"{thr:.2f}")

        if lat and lon:
            st.markdown(f"**📍 Location:** {address or 'Unknown'}")
            st.markdown(f"**🌐 Coordinates:** Latitude `{lat:.5f}`, Longitude `{lon:.5f}`")
        else:
            st.warning("⚠️ Could not extract geolocation from image metadata.")

        st.subheader("Spectral Indices Visualization")
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        axes[0, 0].imshow(idxs["RGB"]); axes[0, 0].set_title("RGB (True Color)"); axes[0, 0].axis("off")
        axes[0, 1].imshow(idxs["NDWI"], cmap="Blues", vmin=-1, vmax=1); axes[0, 1].set_title("NDWI (Water)"); axes[0, 1].axis("off")
        axes[0, 2].imshow(idxs["MNDWI"], cmap="Greens", vmin=-1, vmax=1); axes[0, 2].set_title("MNDWI (Water)"); axes[0, 2].axis("off")
        axes[1, 0].imshow(idxs["NDMI"], cmap="YlGn", vmin=-1, vmax=1); axes[1, 0].set_title("NDMI (Moisture)"); axes[1, 0].axis("off")
        axes[1, 1].imshow(idxs["AWEI"], cmap="Purples", vmin=-1, vmax=1); axes[1, 1].set_title("AWEI (Water)"); axes[1, 1].axis("off")
        axes[1, 2].imshow(overlay_img); axes[1, 2].set_title("Flood Detection Overlay"); axes[1, 2].axis("off")
        plt.tight_layout()
        st.pyplot(fig)

# --- Tab 2 ---
with tab2:
    st.subheader("Export Report")
    if not uploaded:
        st.info("Upload an image via the sidebar to generate a report.")
    else:
        arr, idxs, thr, mask, overlay_img, flood_pct, risk, rag_ctx, rag_img_paths, lat, lon, address = run_analysis(uploaded, ndmi_thr, awei_thr)

        report_data = {
            "location": {
                "latitude": lat,
                "longitude": lon,
                "address": address
            },
            "analysis_parameters": {
                "ndmi_threshold_setting": ndmi_thr,
                "awei_threshold_setting": awei_thr,
                "otsu_ndwi_threshold_calculated": thr
            },
            "results": {
                "flooded_area_percent": flood_pct,
                "risk_score": risk
            },
            "rag_context": {
                "captions": rag_ctx.split('\n'),
                "image_paths": rag_img_paths
            }
        }
        st.json(report_data)
        st.download_button(
            "Download JSON Report",
            data=json.dumps(report_data, indent=2),
            file_name="flood_analysis_report.json",
            mime="application/json"
        )

# --- Tab 3 (CHATBOT) ---
with tab3:
    st.subheader("AI-Powered Reasoning Chat")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_file" not in st.session_state:
        st.session_state.current_file = None

    if not uploaded:
        st.info("Upload an image via the sidebar to start chatting about the analysis.")
    else:
        arr, idxs, thr, mask, overlay_img, flood_pct, risk, rag_ctx, rag_img_paths, lat, lon, address = run_analysis(uploaded, ndmi_thr, awei_thr)

        if st.session_state.current_file != uploaded.name:
            st.session_state.messages = []
            st.session_state.current_file = uploaded.name

        if not client:
            st.warning("⚠️ OpenAI API key not found. AI reasoning is unavailable.")
        else:
            with st.expander("See RAG Context Images (Top 3 Matches)"):
                if not rag_img_paths:
                    st.write("No similar images found in the RAG database.")
                else:
                    captions = rag_ctx.split('\n')
                    for i, (img_path, caption) in enumerate(zip(rag_img_paths, captions)):
                        try:
                            image = Image.open(img_path)
                            st.image(image, caption=f"Match {i+1}: {caption}", use_column_width=True)
                        except Exception as e:
                            st.error(f"Could not load RAG image: {img_path}. Error: {e}")

            system_prompt = f"""
            You are a concise flood analysis expert. Your job is to interpret numerical flood data for a professional audience.
            You are in a chat with a user analyzing a specific satellite image.

            Here is the complete context for the current image:

            Location Data:
            - Address: {address or 'N/A'}
            - Coordinates: ({lat:.5f}, {lon:.5f})

            Analysis Data:
            - Flooded area: {flood_pct:.2f}%
            - Risk score: {risk:.2f} (from 0 to 1)
            - Calculated NDWI Threshold: {thr:.2f}

            Historical Context (from similar images in the database):
            - {rag_ctx}

            You have already shown the user the actual images corresponding to this historical context.
            Use all this context to answer user questions. Be direct and professional.
            """

            if not st.session_state.messages:
                initial_user_prompt = "Based on all the context, provide a concise, expert summary of the flood situation."
                try:
                    with st.spinner("AI is analyzing the results..."):
                        r = client.chat.completions.create(
                            model=MODEL,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": initial_user_prompt}
                            ],
                            max_tokens=250
                        )
                        summary = r.choices[0].message.content.strip()
                        st.session_state.messages.append({"role": "assistant", "content": summary})
                except Exception as e:
                    st.error(f"An error occurred while contacting the AI model: {e}")

            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            if prompt := st.chat_input("Ask about this flood analysis..."):
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            messages_to_send = [{"role": "system", "content": system_prompt}] + st.session_state.messages
                            r = client.chat.completions.create(
                                model=MODEL,
                                messages=messages_to_send,
                                max_tokens=300
                            )
                            response = r.choices[0].message.content.strip()
                            st.markdown(response)
                            st.session_state.messages.append({"role": "assistant", "content": response})
                        except Exception as e:
                            st.error(f"An error occurred: {e}")

# --- Tab 4 ---
with tab4:
    st.subheader("Spectral Index Formulas")
    st.markdown(r"""
The flood detection model relies on several well-established spectral indices to
differentiate water from other land features.

---

**NDWI (Normalized Difference Water Index)**

Highlights open water bodies. It is effective at separating water from land,
but can sometimes confuse water with built-up areas.

$$NDWI = \frac{Green - NIR}{Green + NIR}$$

---

**MNDWI (Modified NDWI)**

Enhances open water features while suppressing noise from built-up land,
making it more reliable than NDWI in urban or semi-urban environments.

$$MNDWI = \frac{Green - SWIR1}{Green + SWIR1}$$

---

**NDMI (Normalized Difference Moisture Index)**

Measures vegetation water content. It is used here as a filter: areas with
high moisture (high NDMI) are likely healthy vegetation, not open floodwater.

$$NDMI = \frac{NIR - SWIR1}{NIR + SWIR1}$$

---

**AWEI (Automated Water Extraction Index)**

Designed to improve water extraction in areas with shadow and dark surfaces
(e.g., building shadows, dark soil), which are often misclassified as water.

$$AWEI = 4 \cdot (Green - SWIR1) - (0.25 \cdot NIR + 2.75 \cdot SWIR2)$$
""")

# --- Tab 5 ---
with tab5:
    st.subheader("Spectral Feature Analytics")
    if not uploaded:
        st.info("Upload an image via the sidebar to view feature analytics.")
    else:
        arr, idxs, thr, mask, overlay_img, flood_pct, risk, rag_ctx, rag_img_paths, lat, lon, address = run_analysis(uploaded, ndmi_thr, awei_thr)

        flat = {"NDWI": idxs["NDWI"].ravel(), "MNDWI": idxs["MNDWI"].ravel(),
                "NDMI": idxs["NDMI"].ravel(), "AWEI": idxs["AWEI"].ravel()}
        df = pd.DataFrame(flat).dropna()

        col1, col2 = st.columns(2)
        thresholds = np.linspace(-0.5, 0.5, 40)
        flood_fracs = [((idxs["NDWI"] > t) & (idxs["NDMI"] < DEFAULT_NDMI_THRESHOLD)
                        & (idxs["AWEI"] < DEFAULT_AWEI_THRESHOLD)).sum() / idxs["NDWI"].size * 100 for t in thresholds]

        with col1:
            fig1, ax1 = plt.subplots()
            sns.histplot(df["NDWI"], bins=50, ax=ax1, kde=True)
            ax1.axvline(thr, linestyle="--", label=f"Otsu Threshold ({thr:.2f})")
            ax1.legend()
            ax1.set_title("NDWI Distribution and Otsu Threshold")
            ax1.set_xlabel("NDWI Value")
            ax1.set_ylabel("Pixel Count")
            st.pyplot(fig1)

        with col2:
            fig2, ax2 = plt.subplots()
            ax2.plot(thresholds, flood_fracs, "-o")
            ax2.axvline(thr, linestyle="--", label="Selected (Otsu) Threshold")
            ax2.set_xlabel("NDWI Threshold")
            ax2.set_ylabel("Calculated Flood Area (%)")
            ax2.legend()
            ax2.set_title("Flood Area Sensitivity to NDWI Threshold")
            st.pyplot(fig2)

        st.markdown(
            """
            ### Plot Interpretations

            * **NDWI Distribution (Left):** Shows the frequency of NDWI pixel values. 
              The red dashed line is the Otsu threshold separating water and non-water clusters.
            * **Flood Area Sensitivity (Right):** Shows how the estimated flood area would change 
              as the NDWI threshold is varied.
            """
        )

        st.markdown("---")
        col3, col4 = st.columns(2)

        with col3:
            fig3, ax3 = plt.subplots()
            sample = df.sample(n=4000) if len(df) > 4000 else df
            ax3.scatter(sample["MNDWI"], sample["NDMI"], s=10, alpha=0.3)
            ax3.set_xlabel("MNDWI (Water)")
            ax3.set_ylabel("NDMI (Moisture)")
            ax3.set_title("MNDWI vs. NDMI Pixel Correlation")
            st.pyplot(fig3)

        with col4:
            fig4, ax4 = plt.subplots()
            sns.heatmap(df.corr(), annot=True, cmap="vlag", ax=ax4, fmt=".2f", center=0)
            ax4.set_title("Spectral Index Correlation Heatmap")
            st.pyplot(fig4)

        st.markdown(
            """
            ### Plot Interpretations

            * **MNDWI vs. NDMI Scatter (Left):** Helps see clusters of pure water vs moist vegetation.
            * **Correlation Heatmap (Right):** Shows how similar or dissimilar the indices are.
            """
        )

# --- Tab 6: MODEL EXPERIMENTS ---
with tab6:
    st.subheader("Model Experiments on SEN12-FLOOD")

    if not os.path.isdir(SEN12_FLOOD_ROOT):
        st.warning("Set SEN12_FLOOD_ROOT to a valid SEN12-FLOOD dataset path to enable experiments.")
    else:
        pairs = discover_sen12_pairs(SEN12_FLOOD_ROOT, max_pairs=30)
        if len(pairs) == 0:
            st.warning("No image/mask pairs found under SEN12_FLOOD_ROOT/images and /masks.")
        else:
            st.markdown(f"Using **{len(pairs)}** SEN12-FLOOD image/mask pairs for evaluation.")

            colA, colB = st.columns(2)
            with colA:
                run_button = st.button("Run Experiments (Baselines + Ablations + RF)")
            with colB:
                st.caption("UNet/DeepLab results are included if you provide trained model paths.")

            if run_button:
                with st.spinner("Running experiments..."):
                    # train RF on all pairs (can be heavy; cached)
                    rf = train_rf_baseline(pairs)

                    unet_model, deeplab_model = load_trained_segmentation_models()

                    results = {
                        "ndwi": [],
                        "ndwi_ndmi": [],
                        "proposed": [],
                        "no_ndmi": [],
                        "no_awei": [],
                        "no_morph": [],
                        "fixed_thr": [],
                        "rf": [],
                        "unet": [],
                        "deeplab": [],
                    }

                    for img_path, mask_path in pairs:
                        arr = load_multiband_image_path(img_path)
                        H, W = arr.shape[1], arr.shape[2]
                        gt = load_gt_mask_path(mask_path, (H, W))
                        idxs = compute_indices(arr)

                        m, _ = method_ndwi_only(idxs, thr=0.3)
                        results["ndwi"].append(compute_binary_metrics(m, gt))

                        m, _ = method_ndwi_ndmi(idxs, ndmi_thr=0.4, thr=0.3)
                        results["ndwi_ndmi"].append(compute_binary_metrics(m, gt))

                        m, _ = method_proposed(idxs, ndmi_thr=0.4, awei_thr=0.5)
                        results["proposed"].append(compute_binary_metrics(m, gt))

                        m, _ = method_no_ndmi(idxs)
                        results["no_ndmi"].append(compute_binary_metrics(m, gt))

                        m, _ = method_no_awei(idxs)
                        results["no_awei"].append(compute_binary_metrics(m, gt))

                        m, _ = method_no_morphology(idxs)
                        results["no_morph"].append(compute_binary_metrics(m, gt))

                        m, _ = method_fixed_threshold(idxs, fixed_thr=0.3)
                        results["fixed_thr"].append(compute_binary_metrics(m, gt))

                        if rf is not None:
                            m_rf = rf_predict_mask(rf, arr)
                            results["rf"].append(compute_binary_metrics(m_rf, gt))

                        if unet_model is not None:
                            with torch.no_grad():
                                x = torch.from_numpy(arr[:4]).unsqueeze(0).float().to(DEVICE)
                                out = unet_model(x)
                                probs = torch.sigmoid(out)
                                pred = (probs[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
                                results["unet"].append(compute_binary_metrics(pred, gt))

                        if deeplab_model is not None:
                            with torch.no_grad():
                                x = torch.from_numpy(arr[:3]).unsqueeze(0).float().to(DEVICE)
                                out = deeplab_model(x)["out"]
                                probs = torch.sigmoid(out)
                                pred = (probs[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
                                results["deeplab"].append(compute_binary_metrics(pred, gt))

                    def avg(metrics_list, key):
                        return float(np.mean([m[key] for m in metrics_list])) if metrics_list else np.nan

                    summary = {}
                    for name, lst in results.items():
                        if not lst:
                            continue
                        summary[name] = {
                            "IoU":       avg(lst, "IoU"),
                            "F1":        avg(lst, "F1"),
                            "Precision": avg(lst, "Precision"),
                            "Recall":    avg(lst, "Recall"),
                            "Accuracy":  avg(lst, "Accuracy"),
                        }

                    if summary:
                        df_res = pd.DataFrame(summary).T
                        st.markdown("### Average Metrics Across Test Scenes")
                        st.dataframe(df_res.style.format("{:.3f}"))

                        st.markdown("""
                        **Notes:**
                        - `ndwi`: simple NDWI threshold baseline.  
                        - `ndwi_ndmi`: NDWI with NDMI vegetation filter.  
                        - `proposed`: full NDWI+NDMI+AWEI+Otsu+morphology pipeline.  
                        - `no_ndmi`, `no_awei`, `no_morph`, `fixed_thr`: ablation variants.  
                        - `rf`: Random Forest on indices + RGB bands.  
                        - `unet`, `deeplab`: deep baselines (shown only if models are provided).
                        """)
                    else:
                        st.warning("No metrics could be computed.")
