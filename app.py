"""WhiskerBond — Streamlit Web App for Pet Breed Identification"""

import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from collections import defaultdict
import os

# --- Model Setup ---
@st.cache_resource
def load_model():
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier = torch.nn.Identity()
    model.eval()
    return model

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def extract_embedding(model, image):
    """Extract embedding from a PIL Image."""
    image = image.convert("RGB")
    image_tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        embedding = model(image_tensor)
    return F.normalize(embedding, p=2, dim=1)

# --- Precompute Breed Embeddings from Dataset ---
@st.cache_resource
def compute_breed_embeddings(_model):
    DATA_DIR = "data/images"
    ANNOTATIONS_FILE = "data/annotations/list.txt"

    if not os.path.exists(ANNOTATIONS_FILE):
        return {}

    breed_to_images = defaultdict(list)
    with open(ANNOTATIONS_FILE, "r") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split()
            if len(parts) != 4:
                continue
            image_name = parts[0]
            breed_name = "_".join(image_name.split("_")[:-1])
            image_path = os.path.join(DATA_DIR, image_name + ".jpg")
            if os.path.exists(image_path):
                breed_to_images[breed_name].append(image_path)

    breed_embeddings = {}
    for breed, images in breed_to_images.items():
        embeddings = []
        for img_path in images[:15]:
            try:
                img = Image.open(img_path).convert("RGB")
                emb = extract_embedding(_model, img)
                embeddings.append(emb)
            except Exception:
                continue
        if embeddings:
            avg = torch.mean(torch.stack(embeddings), dim=0)
            breed_embeddings[breed] = F.normalize(avg, p=2, dim=1)

    return breed_embeddings

def predict_breed(model, image, breed_embeddings, top_k=3):
    embedding = extract_embedding(model, image)
    similarities = {}
    for breed, breed_emb in breed_embeddings.items():
        sim = F.cosine_similarity(embedding, breed_emb).item()
        similarities[breed] = sim
    ranked = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]

# --- App UI ---
st.set_page_config(page_title="WhiskerBond", page_icon="🐾", layout="wide")
st.title("🐾 WhiskerBond — Pet Breed Identification")
st.write("Upload two pet images to check if they belong to the **same breed**.")

model = load_model()
breed_embeddings = compute_breed_embeddings(model)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Image A")
    file_a = st.file_uploader("Upload first pet image", type=["jpg", "jpeg", "png"], key="a")

with col2:
    st.subheader("Image B")
    file_b = st.file_uploader("Upload second pet image", type=["jpg", "jpeg", "png"], key="b")

THRESHOLD = st.sidebar.slider("Similarity Threshold", 0.5, 1.0, 0.85, 0.01)

if file_a and file_b:
    img_a = Image.open(file_a)
    img_b = Image.open(file_b)

    col1.image(img_a, caption="Image A", use_container_width=True)
    col2.image(img_b, caption="Image B", use_container_width=True)

    if st.button("Compare Breeds", type="primary"):
        with st.spinner("Analyzing..."):
            emb_a = extract_embedding(model, img_a)
            emb_b = extract_embedding(model, img_b)
            similarity = F.cosine_similarity(emb_a, emb_b).item()

            result = "✅ Same Breed" if similarity >= THRESHOLD else "❌ Different Breed"
            color = "green" if similarity >= THRESHOLD else "red"

            st.markdown(f"## :{color}[{result}]")
            st.metric("Similarity Score", f"{similarity:.2%}")

            # Breed predictions
            if breed_embeddings:
                st.divider()
                bc1, bc2 = st.columns(2)

                with bc1:
                    st.write("**Image A — Top Breed Matches:**")
                    for breed, score in predict_breed(model, img_a, breed_embeddings, top_k=3):
                        species = "🐱 Cat" if breed[0].isupper() else "🐶 Dog"
                        st.write(f"- **{breed.replace('_', ' ')}** ({species}) — {score:.2%}")

                with bc2:
                    st.write("**Image B — Top Breed Matches:**")
                    for breed, score in predict_breed(model, img_b, breed_embeddings, top_k=3):
                        species = "🐱 Cat" if breed[0].isupper() else "🐶 Dog"
                        st.write(f"- **{breed.replace('_', ' ')}** ({species}) — {score:.2%}")
