"""
Dataset Utilities
==================
Helpers for loading UKBench and ABO image subsets and applying the
geometric / photometric augmentations used to build the three evaluation
splits: Exact Duplicate (ED), Near Duplicate (ND), Transformed Duplicate (TD).
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageEnhance, ImageFilter
import numpy as np


# ---------------------------------------------------------------------------
# Generic image loader
# ---------------------------------------------------------------------------

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def load_images_from_dir(directory: str | Path,
                          limit: int | None = None) -> List[Tuple[str, Image.Image]]:
    """
    Recursively load all supported images from *directory*.

    Args:
        directory: Root folder to scan.
        limit:     Maximum number of images to load (None = all).

    Returns:
        List of (filepath, PIL.Image) tuples.
    """
    paths = [
        p for p in Path(directory).rglob("*")
        if p.suffix.lower() in SUPPORTED_EXTS
    ]
    if limit:
        paths = paths[:limit]

    images = []
    for path in paths:
        try:
            img = Image.open(path).convert("RGB")
            images.append((str(path), img))
        except Exception as e:
            print(f"[WARN] Could not load {path}: {e}")
    return images


# ---------------------------------------------------------------------------
# Photometric augmentations  →  Near Duplicate (ND)
# ---------------------------------------------------------------------------

def photometric_augment(image: Image.Image, seed: int | None = None) -> Image.Image:
    """
    Apply mild photometric changes to simulate near-duplicate conditions:
    brightness shift, contrast adjustment, and optional JPEG re-compression.

    Args:
        image: Source PIL Image.
        seed:  Random seed for reproducibility.

    Returns:
        Augmented PIL Image.
    """
    rng = random.Random(seed)

    img = image.copy()

    # Brightness: scale in [0.7, 1.3]
    brightness_factor = rng.uniform(0.7, 1.3)
    img = ImageEnhance.Brightness(img).enhance(brightness_factor)

    # Contrast: scale in [0.7, 1.3]
    contrast_factor = rng.uniform(0.7, 1.3)
    img = ImageEnhance.Contrast(img).enhance(contrast_factor)

    # Optional Gaussian blur (50% chance)
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.5)))

    # Optional JPEG re-compression (50% chance)
    if rng.random() < 0.5:
        import io
        quality = rng.randint(50, 90)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

    return img


# ---------------------------------------------------------------------------
# Geometric augmentations  →  Transformed Duplicate (TD)
# ---------------------------------------------------------------------------

def geometric_augment(image: Image.Image, seed: int | None = None) -> Image.Image:
    """
    Apply geometric transformations to simulate transformed-duplicate conditions:
    rotation, horizontal flip, random crop + resize, and aspect-ratio change.

    Args:
        image: Source PIL Image.
        seed:  Random seed for reproducibility.

    Returns:
        Augmented PIL Image.
    """
    rng = random.Random(seed)

    img = image.copy()
    w, h = img.size

    # Random rotation in [-30°, 30°]
    angle = rng.uniform(-30, 30)
    img = img.rotate(angle, expand=True, fillcolor=(128, 128, 128))

    # Random horizontal flip (50% chance)
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    # Random crop: keep 70–100% of each dimension
    crop_frac_w = rng.uniform(0.70, 1.0)
    crop_frac_h = rng.uniform(0.70, 1.0)
    nw, nh = img.size
    new_w = int(nw * crop_frac_w)
    new_h = int(nh * crop_frac_h)
    left  = rng.randint(0, nw - new_w)
    upper = rng.randint(0, nh - new_h)
    img   = img.crop((left, upper, left + new_w, upper + new_h))

    # Resize back to original dimensions
    img = img.resize((w, h), Image.LANCZOS)

    return img


# ---------------------------------------------------------------------------
# Dataset subset builders
# ---------------------------------------------------------------------------

def build_exact_duplicate_pairs(
        images: List[Tuple[str, Image.Image]]
) -> List[Tuple[Image.Image, Image.Image, int]]:
    """
    Return (img, exact_copy, label=1) pairs by duplicating each image.
    """
    return [(img.copy(), img.copy(), 1) for _, img in images]


def build_near_duplicate_pairs(
        images: List[Tuple[str, Image.Image]],
        seed: int = 42
) -> List[Tuple[Image.Image, Image.Image, int]]:
    """
    Return (original, photometric_variant, label=1) pairs.
    """
    pairs = []
    for i, (_, img) in enumerate(images):
        variant = photometric_augment(img, seed=seed + i)
        pairs.append((img.copy(), variant, 1))
    return pairs


def build_transformed_duplicate_pairs(
        images: List[Tuple[str, Image.Image]],
        seed: int = 42
) -> List[Tuple[Image.Image, Image.Image, int]]:
    """
    Return (original, geometrically_transformed, label=1) pairs.
    """
    pairs = []
    for i, (_, img) in enumerate(images):
        transformed = geometric_augment(img, seed=seed + i)
        pairs.append((img.copy(), transformed, 1))
    return pairs


def sample_negative_pairs(
        images: List[Tuple[str, Image.Image]],
        n: int,
        seed: int = 42
) -> List[Tuple[Image.Image, Image.Image, int]]:
    """
    Sample *n* random non-duplicate pairs (label=0) from different images.
    """
    rng = random.Random(seed)
    img_list = [img for _, img in images]
    pairs = []
    while len(pairs) < n:
        i, j = rng.sample(range(len(img_list)), 2)
        pairs.append((img_list[i].copy(), img_list[j].copy(), 0))
    return pairs
