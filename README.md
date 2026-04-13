# WhiskerBond — Pet Breed Identification

A system that takes two pet images as input and determines whether they belong to the **same breed**, along with a confidence score and top breed predictions.

## Approach

**Feature Extraction + Cosine Similarity using MobileNetV2**

```
Image A → Preprocess → MobileNetV2 (remove top layer) → Embedding A ─┐
                                                                       ├→ Cosine Similarity → Score → Same/Different
Image B → Preprocess → MobileNetV2 (remove top layer) → Embedding B ─┘
```

### How it works

1. **Preprocessing** — Resize to 256px, center-crop to 224x224, normalize using ImageNet statistics
2. **Feature Extraction** — Pass each image through MobileNetV2 (pretrained on ImageNet) with the classification head removed. This outputs a **1280-dimensional embedding vector** that encodes visual features (fur texture, ear shape, body structure, color patterns)
3. **Comparison** — Compute cosine similarity between the two embedding vectors (score between 0 and 1)
4. **Decision** — If similarity >= 0.75 → "Same Breed", otherwise → "Different Breed"
5. **Breed Prediction (Bonus)** — Compare each image's embedding against precomputed average embeddings per breed from the dataset to identify the top-3 most likely breed names

### Why this approach over alternatives?

| Approach | Limitation |
|----------|-----------|
| Classify-then-compare | Brittle — one misclassification = wrong answer. No confidence score |
| Train from scratch | Needs large dataset + GPU + time. Overkill for this task |
| Siamese network | Complex to train and explain. Better for production, not a 2-day task |
| **Feature extraction + similarity** | **Simple, no training needed, naturally gives confidence scores, handles unseen breeds** |

## Model / Architecture

- **MobileNetV2** — Lightweight CNN pretrained on ImageNet (1000 classes including 120+ dog breeds)
- Used as a **feature extractor** (classification head removed)
- Output: 1280-dimensional L2-normalized embedding per image
- **Cosine similarity** for comparison with threshold-based decision

## Dataset

- **Oxford-IIIT Pets Dataset**
- 7,390 images across 37 breeds (12 cats + 25 dogs)
- Used for evaluation and precomputing breed reference embeddings
- Not used for training (model is pretrained)

## Project Structure

```
WhiskerBond/
├── whisker_bond.ipynb    # Full pipeline notebook with examples and evaluation
├── app.py                # Streamlit web app (bonus)
├── requirements.txt      # Python dependencies
├── README.md             # This file
└── data/
    ├── images/           # Oxford-IIIT Pets images
    └── annotations/      # Ground truth labels
```

## Setup & Installation

```bash
# Clone the repository
git clone <repo-url>
cd WhiskerBond

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download dataset (Oxford-IIIT Pets)
# Place images in data/images/ and annotations in data/annotations/
```

## Running

### Jupyter Notebook (recommended for review)
```bash
jupyter notebook whisker_bond.ipynb
```
Run all cells sequentially. The notebook contains:
- Dataset exploration
- Model setup and feature extraction
- Same/different breed comparison with visual examples
- Breed name prediction
- Evaluation on 200 test pairs with accuracy metrics
- Similarity score distribution plot

### Streamlit Web App (bonus)
```bash
streamlit run app.py
```
Upload two pet images and get instant results with breed predictions.

## Bonus Features Implemented

- **Confidence score** — Cosine similarity value (0-1) shown alongside result
- **Top breed matches** — Shows top-3 predicted breed names for each image
- **Cats + Dogs support** — Works with both species (37 breeds total)
- **Web app** — Streamlit UI with image upload
- **Embeddings + similarity scoring** — Core approach uses embedding comparison

## Limitations

- **Threshold sensitivity** — The 0.85 threshold works well on average but may need tuning for visually similar breeds (e.g., Labrador vs Golden Retriever)
- **ImageNet bias** — MobileNetV2 was trained on ImageNet which has more dog breeds than cat breeds, so dog breed identification may be more accurate
- **Image quality** — Performance depends on clear, well-lit photos of the pet. Heavily occluded, blurry, or multi-pet images may reduce accuracy
- **Breed coverage** — Limited to the 37 breeds in Oxford-IIIT Pets for breed name prediction, though the same/different comparison works for any breed
- **No fine-tuning** — Using pretrained weights directly; fine-tuning on pet-specific data could improve accuracy
