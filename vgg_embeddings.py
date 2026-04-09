"""
VGG-16 CNN Embedding Model
============================
Uses a pretrained VGG-16 as a fixed feature extractor. The classification
head is removed; Global Average Pooling converts the final conv feature
maps into a fixed-length embedding vector. Similarity is measured with
cosine similarity.

Reference:
    Simonyan, K. & Zisserman, A. (2015). Very Deep Convolutional Networks
    for Large-Scale Image Recognition. ICLR 2015.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms


# ---------------------------------------------------------------------------
# ImageNet preprocessing (standard normalisation)
# ---------------------------------------------------------------------------
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

_preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------

class VGGEmbedder:
    """
    Extracts fixed-length embeddings from images using VGG-16 + GAP.

    Args:
        device: 'cuda' | 'cpu' | None (auto-detect).
    """

    def __init__(self, device: str | None = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Load pretrained VGG-16 and drop the classifier head
        backbone = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        # Keep only conv features; discard avgpool + classifier
        self.features: nn.Module = backbone.features.to(self.device).eval()

        # Global Average Pooling (reduces spatial dims to 1×1)
        self.gap = nn.AdaptiveAvgPool2d(1)

    @torch.no_grad()
    def embed(self, image: Image.Image) -> np.ndarray:
        """
        Compute the CNN embedding for a single PIL image.

        Pipeline:
            image → preprocess → VGG-16 conv layers → GAP → L2-normalise

                z = GAP(CNN_conv(I))    (eq. 10 in paper)

        Args:
            image: PIL Image.

        Returns:
            1-D numpy float32 array of shape (512,).
        """
        tensor = _preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        feature_maps = self.features(tensor)          # (1, 512, h, w)
        z = self.gap(feature_maps).flatten(1)         # (1, 512)
        z = F.normalize(z, p=2, dim=1)               # L2 normalise
        return z.squeeze(0).cpu().numpy()

    def embed_batch(self, images: list[Image.Image],
                    batch_size: int = 32) -> np.ndarray:
        """
        Compute embeddings for a list of PIL images in mini-batches.

        Args:
            images:     List of PIL Images.
            batch_size: Mini-batch size.

        Returns:
            2-D numpy float32 array of shape (N, 512).
        """
        embeddings = []
        for i in range(0, len(images), batch_size):
            batch = images[i: i + batch_size]
            tensors = torch.stack(
                [_preprocess(img.convert("RGB")) for img in batch]
            ).to(self.device)
            with torch.no_grad():
                fmaps = self.features(tensors)
                z = self.gap(fmaps).flatten(1)
                z = F.normalize(z, p=2, dim=1)
            embeddings.append(z.cpu().numpy())
        return np.vstack(embeddings)


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------

def cosine_similarity(z1: np.ndarray, z2: np.ndarray) -> float:
    """
    Cosine similarity between two embedding vectors.

        sim(z1, z2) = (z1 · z2) / (||z1|| ||z2||)     (eq. 11 in paper)

    For L2-normalised vectors this simplifies to  z1 · z2.

    Returns:
        Float in [-1, 1]; values close to 1 indicate near-duplicates.
    """
    z1 = z1 / (np.linalg.norm(z1) + 1e-10)
    z2 = z2 / (np.linalg.norm(z2) + 1e-10)
    return float(np.dot(z1, z2))


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python vgg_embeddings.py <image1> <image2>")
        sys.exit(1)

    embedder = VGGEmbedder()

    img1 = Image.open(sys.argv[1])
    img2 = Image.open(sys.argv[2])

    z1 = embedder.embed(img1)
    z2 = embedder.embed(img2)

    sim = cosine_similarity(z1, z2)
    print(f"Embedding dimension : {z1.shape[0]}")
    print(f"Cosine similarity   : {sim:.4f}")

    # Duplicate decision thresholds (from paper Section 4.3)
    if sim >= 0.95:
        label = "Exact / Near-Identical"
    elif sim >= 0.80:
        label = "Transformation / Near-Duplicate"
    else:
        label = "Unrelated / Dissimilar"
    print(f"Classification      : {label}")
