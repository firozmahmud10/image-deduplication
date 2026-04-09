"""
Difference Hash (DHash) Implementation
========================================
Encodes local horizontal brightness gradients by comparing each pixel
to its right neighbour in a 9×8 grayscale image → 64-bit descriptor.

Reference:
    Zauner, C. (2010). Implementation and Benchmarking of Perceptual
    Image Hash Functions. University of Applied Sciences Hagenberg.
"""

import numpy as np
from PIL import Image


def compute_dhash(image: Image.Image, hash_size: int = 8) -> np.ndarray:
    """
    Compute the Difference Hash (DHash) of an image.

    Args:
        image:     PIL Image (any mode).
        hash_size: Produces hash_size² bits. Default 8 → 64 bits.
                   Image is resized to (hash_size+1) × hash_size.

    Returns:
        Binary hash as a 1-D numpy array (length = hash_size²).
    """
    # Step 1 – Resize to (n+1)×n; the extra column enables pairwise comparison
    img = image.convert("L").resize(
        (hash_size + 1, hash_size), Image.LANCZOS
    )

    # Step 2 – Pixel matrix  I(i,j)  of shape  (hash_size, hash_size+1)
    pixels = np.array(img, dtype=np.float32)  # rows × cols

    # Step 3 – Horizontal difference field  D(i,j) = 1 if I(i,j) > I(i,j+1)
    # Compare columns 0..n-1  vs  columns 1..n
    diff = pixels[:, :-1] > pixels[:, 1:]   # shape: (hash_size, hash_size)

    # Step 4 – Flatten row-wise to get 64-bit fingerprint
    hash_bits = diff.flatten().astype(np.uint8)

    return hash_bits


def hamming_distance(hash1: np.ndarray, hash2: np.ndarray) -> int:
    """Number of differing bit positions between two binary hash arrays."""
    if hash1.shape != hash2.shape:
        raise ValueError("Hash arrays must have the same length.")
    return int(np.sum(hash1 != hash2))


def hamming_similarity(hash1: np.ndarray, hash2: np.ndarray) -> float:
    """
    Normalised similarity in [0, 1].

        s_hash = 1 − d_H / n_bits
    """
    return 1.0 - hamming_distance(hash1, hash2) / hash1.size


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python dhash.py <image1> <image2>")
        sys.exit(1)

    img1 = Image.open(sys.argv[1])
    img2 = Image.open(sys.argv[2])

    h1 = compute_dhash(img1)
    h2 = compute_dhash(img2)

    dist = hamming_distance(h1, h2)
    sim  = hamming_similarity(h1, h2)

    print(f"DHash 1 : {''.join(map(str, h1))}")
    print(f"DHash 2 : {''.join(map(str, h2))}")
    print(f"Hamming distance : {dist}")
    print(f"Normalised similarity : {sim:.4f}")
