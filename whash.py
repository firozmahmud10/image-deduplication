"""
Wavelet Hash (WHash) Implementation
======================================
Applies a 2-D Haar wavelet transform to a 64×64 grayscale image,
extracts the approximation sub-band, and thresholds coefficients against
the sub-band median → 64-bit descriptor.

Reference:
    Porwik, P. & Lisowska, A. (2004). The Haar-wavelet transform in
    digital image processing. Machine Graphics & Vision, 13, 79–98.
"""

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Minimal 2-D Haar Wavelet (single-level)
# ---------------------------------------------------------------------------

def _haar1d(signal: np.ndarray) -> np.ndarray:
    """Single-level 1-D Haar transform on the last axis."""
    n = signal.shape[-1]
    assert n % 2 == 0, "Signal length must be even."
    even = signal[..., 0::2]
    odd  = signal[..., 1::2]
    approx = (even + odd) / 2.0
    detail = (even - odd) / 2.0
    return np.concatenate([approx, detail], axis=-1)


def haar2d(image: np.ndarray) -> tuple:
    """
    Single-level 2-D Haar wavelet decomposition.

    Args:
        image: 2-D numpy array of shape (H, W).

    Returns:
        (A, H_band, V_band, D_band) — approximation and three detail sub-bands,
        each of shape (H//2, W//2).
    """
    # Apply 1-D Haar along rows, then along columns
    row_transformed = _haar1d(image)           # shape: (H, W)
    col_transformed = _haar1d(row_transformed.T).T  # shape: (H, W)

    h2, w2 = image.shape[0] // 2, image.shape[1] // 2
    A      = col_transformed[:h2, :w2]   # low–low  (approximation)
    H_band = col_transformed[:h2, w2:]   # low–high (horizontal detail)
    V_band = col_transformed[h2:, :w2]   # high–low (vertical detail)
    D_band = col_transformed[h2:, w2:]   # high–high (diagonal detail)

    return A, H_band, V_band, D_band


# ---------------------------------------------------------------------------
# WHash
# ---------------------------------------------------------------------------

def compute_whash(image: Image.Image,
                  img_size: int = 64,
                  hash_size: int = 8) -> np.ndarray:
    """
    Compute the Wavelet Hash (WHash) of an image.

    Args:
        image:     PIL Image (any mode).
        img_size:  Resize target before wavelet transform. Default 64.
        hash_size: Side length of the final hash grid. Default 8 → 64 bits.
                   Must satisfy img_size // 2^levels == hash_size.

    Returns:
        Binary hash as a 1-D numpy array (length = hash_size²).
    """
    # Step 1 – Resize to img_size × img_size and convert to grayscale
    img = image.convert("L").resize((img_size, img_size), Image.LANCZOS)
    pixels = np.array(img, dtype=np.float32)

    # Step 2 – Apply 2-D Haar wavelet; iterate to reach hash_size resolution
    A = pixels
    while A.shape[0] > hash_size:
        A, _, _, _ = haar2d(A)

    # A now has shape (hash_size, hash_size) — the approximation sub-band

    # Step 3 – Median threshold: τ = median(A)
    tau       = np.median(A)
    hash_bits = (A >= tau).flatten().astype(np.uint8)  # length: hash_size²

    return hash_bits


def hamming_distance(hash1: np.ndarray, hash2: np.ndarray) -> int:
    """Number of differing bit positions between two binary hash arrays."""
    if hash1.shape != hash2.shape:
        raise ValueError("Hash arrays must have the same length.")
    return int(np.sum(hash1 != hash2))


def hamming_similarity(hash1: np.ndarray, hash2: np.ndarray) -> float:
    """Normalised similarity in [0, 1]: s = 1 − d_H / n_bits."""
    return 1.0 - hamming_distance(hash1, hash2) / hash1.size


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python whash.py <image1> <image2>")
        sys.exit(1)

    img1 = Image.open(sys.argv[1])
    img2 = Image.open(sys.argv[2])

    h1 = compute_whash(img1)
    h2 = compute_whash(img2)

    dist = hamming_distance(h1, h2)
    sim  = hamming_similarity(h1, h2)

    print(f"WHash 1 : {''.join(map(str, h1))}")
    print(f"WHash 2 : {''.join(map(str, h2))}")
    print(f"Hamming distance : {dist}")
    print(f"Normalised similarity : {sim:.4f}")
