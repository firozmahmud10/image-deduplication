# Comparative Evaluation of Perceptual Hashing and Deep Embedding Methods for Robust and Efficient Image Deduplication

[![Paper](https://img.shields.io/badge/Paper-Electronics%202026-blue)](https://doi.org/10.3390/electronics15071493)
[![Python](https://img.shields.io/badge/Python-3.10-yellow)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange)](https://pytorch.org/)

Code for:

> **Md Firoz Mahmud†, Zerin Nusrat†, W. David Pan.** "Comparative Evaluation of Perceptual Hashing and Deep Embedding Methods for Robust and Efficient Image Deduplication." *Electronics* 2026, 15(7), 1493. https://doi.org/10.3390/electronics15071493
>
> † These authors contributed equally to this work. Open access (CC BY 4.0).

## Why this matters

Large image collections, such as the datasets used to train AI models and medical or product image archives, contain many exact and near-duplicate images. Duplicates waste storage and bandwidth, and in machine learning they can leak test images into training data and inflate reported accuracy. Removing them is a form of data reduction that complements compression.

This repository provides a single, controlled comparison of five widely used deduplication methods under identical preprocessing, thresholds and metrics, so practitioners can choose the right method for their speed and robustness needs.

## Methods compared

| Method | Domain | Representation | Similarity |
|---|---|---|---|
| AHash | Spatial (mean threshold) | 64-bit hash | Hamming |
| DHash | Spatial (gradient) | 64-bit hash | Hamming |
| PHash | Frequency (DCT) | 64-bit hash | Hamming |
| WHash | Wavelet (Haar) | 64-bit hash | Hamming |
| CNN | Pretrained VGG-16 + global average pooling | 512-d embedding | Cosine |

## Key results (UKBench)

**Mean average precision at the moderate threshold**

| Method | Near duplicate | Transformed | Exact duplicate |
|---|---|---|---|
| AHash | 0.0412 | 0.0761 | 0.5190 |
| DHash | 0.0203 | 0.0705 | 0.8503 |
| PHash | 0.0161 | 0.0801 | 0.9944 |
| WHash | 0.0351 | 0.0624 | 0.4671 |
| **CNN (VGG-16)** | **0.4182** | **0.6080** | **0.9958** |

**F1-score:** the CNN embedding reaches about 0.88 on near duplicates and about 0.92 on transformed duplicates, while all hashing methods stay low (see the paper, Figure 10).

**Runtime, near-duplicate subset (encoding + search, seconds)**

| AHash | DHash | PHash | WHash | CNN |
|---|---|---|---|---|
| 39.8 | 50.0 | 49.7 | 53.7 | 239.9 |

**Takeaway:** there is a clear trade-off between speed and robustness. Perceptual hashes are fast and excellent for exact duplicates but fail under viewpoint changes and geometric transformations; CNN embeddings are far more robust but about four to six times slower.

| Use case | Suggested method |
|---|---|
| Fast exact-duplicate removal | PHash or DHash |
| Robustness to rotation, flipping and cropping | CNN (VGG-16) |
| Large-scale, high-throughput screening | AHash or DHash |

## Datasets

| Dataset | Size | Subsets used |
|---|---|---|
| [UKBench](https://archive.org/details/ukbench) | 10,200 images of 2,550 objects | Exact: 5,100 · Near: 10,200 · Transformed: 10,200 |
| [Amazon Berkeley Objects (ABO)](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) | 398,212 images of 147,702 products | Exact: 2,000 · Near: 3,000 · Transformed: 3,000 |

- **Exact duplicate:** pixel-identical copies.
- **Near duplicate:** visually similar images, for example the same object under small viewpoint, lighting or photometric changes.
- **Transformed duplicate:** geometric changes such as rotation, cropping, flipping and aspect-ratio changes.

The datasets are not redistributed here; download them from the links above.

## Repository contents

| File | Purpose |
|---|---|
| `ahash.py`, `dhash.py`, `phash.py`, `whash.py` | The four perceptual hashes, each with Hamming distance and similarity |
| `vgg_embeddings.py` | VGG-16 feature extractor (`VGGEmbedder`) and cosine similarity |
| `metrics.py` | Precision, recall, F1, ROC/AUC, PR curves, MAP, NDCG, Jaccard index and runtime timing |
| `dataset.py` | Image loading, photometric and geometric augmentations, and construction of exact, near and transformed duplicate pairs |
| `requirements.txt` | Python dependencies |

## Installation

```bash
git clone https://github.com/firozmahmud10/image-deduplication.git
cd image-deduplication
pip install -r requirements.txt
```

## Quick start

```python
from PIL import Image
from phash import compute_phash, hamming_similarity
from vgg_embeddings import VGGEmbedder, cosine_similarity

img1 = Image.open("image1.jpg")
img2 = Image.open("image2.jpg")

# Perceptual hash
print("PHash similarity:", hamming_similarity(compute_phash(img1), compute_phash(img2)))

# CNN embedding
embedder = VGGEmbedder()
print("CNN cosine similarity:", cosine_similarity(embedder.embed(img1), embedder.embed(img2)))
```

## Related work

- Lossless compression with a Vision Transformer and deep autoencoders: [Lossless-Compression-ViT-Autoencoder](https://github.com/firozmahmud10/Lossless-Compression-ViT-Autoencoder) (*Computers* 2025)
- Joint classification and compression of red blood cell images: [Lossy-Compression](https://github.com/firozmahmud10/Lossy-Compression) (*Electronics* 2025)

## Citation

```bibtex
@article{mahmud2026image,
  title   = {Comparative Evaluation of Perceptual Hashing and Deep Embedding Methods for Robust and Efficient Image Deduplication},
  author  = {Mahmud, Md Firoz and Nusrat, Zerin and Pan, W. David},
  journal = {Electronics},
  volume  = {15},
  number  = {7},
  pages   = {1493},
  year    = {2026},
  doi     = {10.3390/electronics15071493}
}
```

## Authors

Md Firoz Mahmud, Zerin Nusrat and W. David Pan, Department of Electrical and Computer Engineering, The University of Alabama in Huntsville. Correspondence: W. David Pan (pand@uah.edu).
