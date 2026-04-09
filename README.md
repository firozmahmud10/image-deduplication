# 🔍 Comparative Evaluation of Perceptual Hashing and Deep Embedding Methods for Robust and Efficient Image Deduplication

[![Paper](https://img.shields.io/badge/Paper-MDPI%20Electronics%202026-blue)](https://doi.org/10.3390/electronics15071493)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-green)](https://creativecommons.org/licenses/by/4.0/)
[![Python](https://img.shields.io/badge/Python-3.10-yellow)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange)](https://pytorch.org/)

> **Published in:** *Electronics*, MDPI, 2026, Vol. 15, Issue 7, Article 1493  
> **Authors:** Md Firoz Mahmud, Zerin Nusrat, W. David Pan  
> **Institution:** Department of Electrical and Computer Engineering, University of Alabama in Huntsville

---

## 📄 Abstract

The rapid growth in large-scale image repositories has made exact and near-duplicate images increasingly common, creating substantial redundancy that wastes storage resources and reduces retrieval efficiency. This study conducts a **unified, controlled evaluation** of five commonly used deduplication methods:

- Four classical perceptual hashes: **AHash, DHash, PHash, WHash**
- One CNN-based deep embedding model: **VGG-16**

Evaluated on the **UKBench** and **Amazon Berkeley Objects (ABO)** datasets across three duplicate categories: exact duplicates, near-duplicates, and geometrically transformed duplicates.

**Key finding:** A clear trade-off exists between speed and robustness — hashing methods are fast but fragile under geometric transformations, while CNN embeddings are robust but computationally expensive.

---

## 🗂️ Repository Structure

```
image-deduplication/
│
├── README.md
├── requirements.txt
│
├── src/
│   ├── hashing/
│   │   ├── ahash.py          # Average Hash
│   │   ├── dhash.py          # Difference Hash
│   │   ├── phash.py          # Perceptual Hash (DCT-based)
│   │   └── whash.py          # Wavelet Hash
│   │
│   ├── cnn/
│   │   └── vgg_embeddings.py # VGG-16 CNN feature extractor
│   │
│   ├── evaluation/
│   │   ├── metrics.py        # MAP, NDCG, Jaccard, PR, ROC, F1
│   │   └── pipeline.py       # Full evaluation pipeline
│   │
│   └── utils/
│       ├── dataset.py        # Dataset loading & subset creation
│       └── transforms.py     # Image augmentation transforms
│
├── notebooks/
│   ├── 01_dataset_preparation.ipynb
│   ├── 02_feature_extraction.ipynb
│   ├── 03_evaluation_ukbench.ipynb
│   └── 04_evaluation_abo.ipynb
│
└── results/
    ├── ukbench/
    └── abo/
```

---

## 📊 Methods Overview

### Perceptual Hashing Methods

| Method | Domain | Hash Size | Similarity Metric |
|--------|--------|-----------|-------------------|
| **AHash** | Spatial (mean threshold) | 64-bit | Hamming Distance |
| **DHash** | Spatial (gradient) | 64-bit | Hamming Distance |
| **PHash** | Frequency (DCT) | 64-bit | Hamming Distance |
| **WHash** | Wavelet (Haar) | 64-bit | Hamming Distance |

### Deep Learning Method

| Method | Architecture | Embedding Dim | Similarity Metric |
|--------|-------------|---------------|-------------------|
| **CNN** | VGG-16 (pretrained) | 512-d | Cosine Similarity |

---

## 📈 Key Results Summary

### UKBench Dataset — MAP @ Moderate Threshold

| Method | Near Duplicate | Transformed | Exact Duplicate |
|--------|---------------|-------------|-----------------|
| AHash  | 0.0412 | 0.0761 | 0.5190 |
| DHash  | 0.0203 | 0.0705 | 0.8503 |
| PHash  | 0.0161 | 0.0801 | **0.9944** |
| WHash  | 0.0351 | 0.0624 | 0.4671 |
| **CNN**| **0.4182** | **0.6080** | **0.9958** |

### F1-Score (UKBench)

| Method | Near Duplicate | Transformed |
|--------|---------------|-------------|
| Hashing (best) | ~0.204 | ~0.145 |
| **CNN** | **0.880** | **0.919** |

### Runtime Comparison (UKBench Near Duplicate)

| Method | Total Time (sec) |
|--------|-----------------|
| AHash  | 39.8 ✅ |
| DHash  | 50.0 ✅ |
| PHash  | 49.7 ✅ |
| WHash  | 53.7 ✅ |
| **CNN**| **239.9** ⚠️ |

> CNN is **~4–6× slower** than hashing methods but significantly more accurate.

---

## 🧭 Decision Framework

| Use Case | Recommended Method |
|----------|-------------------|
| High-speed exact matching | DHash / AHash |
| Robustness to rotation & flipping | CNN (VGG-16) |
| Near-duplicate (lighting/compression) | CNN / PHash |
| Large-scale web crawling (high throughput) | AHash / DHash |
| High precision on diverse product images | CNN (VGG-16) |

---

## 🛠️ Installation

```bash
git clone https://github.com/firozmahmud10/image-deduplication.git
cd image-deduplication
pip install -r requirements.txt
```

### Requirements

```
torch>=2.0.0
torchvision>=0.15.0
imagehash>=4.3.1
imagededup>=0.3.2
Pillow>=10.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
tqdm>=4.65.0
jupyter>=1.0.0
```

---

## 🚀 Quick Start

```python
from src.hashing.phash import compute_phash, hamming_similarity
from src.cnn.vgg_embeddings import VGGEmbedder, cosine_similarity
from PIL import Image

# --- Perceptual Hashing ---
img1 = Image.open("image1.jpg")
img2 = Image.open("image2.jpg")

h1 = compute_phash(img1)
h2 = compute_phash(img2)
similarity = hamming_similarity(h1, h2)
print(f"PHash similarity: {similarity:.4f}")

# --- CNN Embedding ---
embedder = VGGEmbedder()
z1 = embedder.embed(img1)
z2 = embedder.embed(img2)
sim = cosine_similarity(z1, z2)
print(f"CNN cosine similarity: {sim:.4f}")
```

---

## 📂 Datasets

| Dataset | Images | Objects | Subsets Used |
|---------|--------|---------|-------------|
| [UKBench](https://archive.org/details/ukbench) | 10,200 | 2,550 | ED: 5,100 · ND: 10,200 · TD: 10,200 |
| [Amazon Berkeley Objects (ABO)](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) | 398,212 | 147,702 | ED: 2,000 · ND: 3,000 · TD: 3,000 |

**Subset definitions:**
- **ED (Exact Duplicate):** Pixel-identical image copies
- **ND (Near Duplicate):** Minor photometric variations (brightness, contrast, JPEG compression)
- **TD (Transformed Duplicate):** Geometric changes — rotation, cropping, flipping, scaling

---

## 📐 Evaluation Metrics

| Metric | Purpose |
|--------|---------|
| **Precision / Recall** | Retrieval accuracy |
| **ROC / AUC** | Binary classification behavior |
| **F1-Score** | Harmonic mean of precision & recall |
| **MAP** | Ranking quality |
| **NDCG** | Rank-weighted relevance |
| **Jaccard Index** | Set overlap between retrieved & ground truth |
| **Runtime** | Computational efficiency |

---

## 📜 Citation

If you use this code or findings in your research, please cite:

```bibtex
@article{mahmud2026image,
  title     = {Comparative Evaluation of Perceptual Hashing and Deep Embedding Methods 
               for Robust and Efficient Image Deduplication},
  author    = {Mahmud, Md Firoz and Nusrat, Zerin and Pan, W. David},
  journal   = {Electronics},
  volume    = {15},
  number    = {7},
  pages     = {1493},
  year      = {2026},
  publisher = {MDPI},
  doi       = {10.3390/electronics15071493}
}
```

---

## 👥 Authors

- **Md Firoz Mahmud** — MS in Electrical Engineering, UAH · [GitHub](https://github.com/firozmahmud10) · [LinkedIn](https://www.linkedin.com/in/md-firoz-mahmud-421491134/)
- **Zerin Nusrat** — UAH
- **W. David Pan** — UAH (Correspondence: pand@uah.edu)

---

## 📄 License

This project is licensed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/), consistent with the open-access publication.
