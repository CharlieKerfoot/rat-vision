#!/usr/bin/env python3
"""Download rat images from iNaturalist and organize into ImageFolder layout."""

import argparse
import hashlib
import random
import shutil
from pathlib import Path
from urllib.parse import urlparse

import requests
from tqdm import tqdm

INATURALIST_API = "https://api.inaturalist.org/v1"

# Rattus norvegicus taxon ID on iNaturalist
RATTUS_TAXON_ID = 44576

# NYC bounding box (approximate)
NYC_BOUNDS = {
    "nelat": 40.92,
    "nelng": -73.70,
    "swlat": 40.49,
    "swlng": -74.26,
}


def fetch_rat_image_urls(max_images: int = 1000, per_page: int = 200) -> list[str]:
    """Fetch rat photo URLs from iNaturalist API (NYC observations)."""
    urls = []
    page = 1
    while len(urls) < max_images:
        params = {
            "taxon_id": RATTUS_TAXON_ID,
            "quality_grade": "research",
            "photos": True,
            "per_page": min(per_page, max_images - len(urls)),
            "page": page,
            **NYC_BOUNDS,
        }
        resp = requests.get(f"{INATURALIST_API}/observations", params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        if not results:
            break
        for obs in results:
            for photo in obs.get("photos", []):
                url = photo.get("url", "")
                if url:
                    # Replace "square" with "medium" for better resolution
                    urls.append(url.replace("square", "medium"))
                    if len(urls) >= max_images:
                        break
        page += 1
        print(f"  Fetched {len(urls)} rat image URLs so far...")
    return urls


def fetch_indoor_scene_urls(max_images: int = 1000) -> list[str]:
    """Fetch indoor/apartment scene images from iNaturalist (non-animal observations).

    Uses observations with no taxon (just place-based photos) near NYC
    as a source of indoor/urban background images. Users are encouraged
    to supplement with their own apartment photos.
    """
    urls = []
    page = 1
    # Search for non-animal observations in NYC (will include many indoor/urban scenes)
    while len(urls) < max_images:
        params = {
            "quality_grade": "casual",
            "photos": True,
            "per_page": min(200, max_images - len(urls)),
            "page": page,
            "iconic_taxa": "unknown",
            **NYC_BOUNDS,
        }
        resp = requests.get(f"{INATURALIST_API}/observations", params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        if not results:
            break
        for obs in results:
            for photo in obs.get("photos", []):
                url = photo.get("url", "")
                if url:
                    urls.append(url.replace("square", "medium"))
                    if len(urls) >= max_images:
                        break
        page += 1
        print(f"  Fetched {len(urls)} background image URLs so far...")
    return urls


def download_images(urls: list[str], output_dir: Path) -> int:
    """Download images to output_dir. Returns number successfully downloaded."""
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for url in tqdm(urls, desc=f"Downloading to {output_dir.name}"):
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            # Use URL hash as filename to avoid duplicates
            name = hashlib.md5(url.encode()).hexdigest() + ".jpg"
            (output_dir / name).write_bytes(resp.content)
            downloaded += 1
        except requests.RequestException:
            continue
    return downloaded


def organize_dataset(source_dir: Path, output_dir: Path, val_split: float = 0.2) -> None:
    """Split images in source_dir into train/val under output_dir.

    Use this if you have your own images organized as:
        source_dir/{rat,no_rat}/*.jpg
    """
    for class_name in ["rat", "no_rat"]:
        class_dir = source_dir / class_name
        if not class_dir.exists():
            print(f"Warning: {class_dir} not found, skipping")
            continue

        images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        random.shuffle(images)
        split_idx = int(len(images) * (1 - val_split))

        train_dir = output_dir / "train" / class_name
        val_dir = output_dir / "val" / class_name
        train_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)

        for img in images[:split_idx]:
            shutil.copy2(img, train_dir / img.name)
        for img in images[split_idx:]:
            shutil.copy2(img, val_dir / img.name)

        print(f"  {class_name}: {split_idx} train, {len(images) - split_idx} val")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and organize rat detection dataset")
    parser.add_argument("--output", type=Path, default=Path("data"), help="Output directory")
    parser.add_argument("--max-images", type=int, default=500, help="Max images per class")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument(
        "--organize-only",
        type=Path,
        default=None,
        help="Skip download; organize existing images from this directory",
    )
    args = parser.parse_args()

    if args.organize_only:
        print("Organizing existing images...")
        organize_dataset(args.organize_only, args.output, args.val_split)
        return

    raw_dir = args.output / "raw"

    print("Fetching rat image URLs from iNaturalist...")
    rat_urls = fetch_rat_image_urls(max_images=args.max_images)
    print(f"Found {len(rat_urls)} rat image URLs")

    print("Fetching background image URLs...")
    bg_urls = fetch_indoor_scene_urls(max_images=args.max_images)
    print(f"Found {len(bg_urls)} background image URLs")

    print("\nDownloading rat images...")
    rat_dir = raw_dir / "rat"
    n_rat = download_images(rat_urls, rat_dir)
    print(f"Downloaded {n_rat} rat images")

    print("Downloading background images...")
    bg_dir = raw_dir / "no_rat"
    n_bg = download_images(bg_urls, bg_dir)
    print(f"Downloaded {n_bg} background images")

    print("\nOrganizing into train/val splits...")
    organize_dataset(raw_dir, args.output, args.val_split)
    print("Done!")


if __name__ == "__main__":
    main()
