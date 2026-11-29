#!/usr/bin/env python3
"""
File: process_dataset.py
Description: Script to center-crop dataset images to 16:9 aspect ratio and 
             resize them to 3 standard resolutions:
             - small_720p  : 1280 x 720
             - medium_1080p: 1920 x 1080
             - large_4k    : 3840 x 2160
Usage:
    # Auto mode: Scan and process the entire dataset/ directory according to project layout:
    python src/tools/common/process_dataset.py --auto

    # Single folder or single image mode:
    python src/tools/common/process_dataset.py -i <path_to_img_or_dir> -o <output_directory>
"""

import os
import sys
import argparse
import glob
from pathlib import Path
from PIL import Image, ImageOps

# Target resolutions (16:9)
RESOLUTIONS = {
    "small_720p": (1280, 720),
    "medium_1080p": (1920, 1080),
    "large_4k": (3840, 2160),
}

# Pillow Lanczos resampling compatibility
try:
    RESAMPLE_FILTER = Image.Resampling.LANCZOS
except AttributeError:
    RESAMPLE_FILTER = Image.LANCZOS


def crop_to_16_9(img: Image.Image, anchor: str = "center") -> Image.Image:
    """
    Crops an image to exact 16:9 aspect ratio.
    anchor: 'center' (default), 'bottom' (keeps bottom edge, crops top), or 'top' (keeps top edge, crops bottom).
    """
    w, h = img.size
    target_ratio = 16.0 / 9.0
    current_ratio = w / h

    if abs(current_ratio - target_ratio) < 1e-4:
        return img

    if current_ratio > target_ratio:
        # Image is wider than 16:9 -> crop left and right
        new_w = int(round(h * target_ratio))
        left = (w - new_w) // 2
        right = left + new_w
        return img.crop((left, 0, right, h))
    else:
        # Image is taller than 16:9 -> crop top and bottom
        new_h = int(round(w / target_ratio))
        if anchor == "bottom":
            top = h - new_h
            bottom = h
        elif anchor == "top":
            top = 0
            bottom = new_h
        else:  # default "center"
            top = (h - new_h) // 2
            bottom = top + new_h
        return img.crop((0, top, w, bottom))


def process_image(img_path: Path, output_base_dir: Path, custom_filename: str = None, anchor: str = "center"):
    """
    Reads an image, corrects EXIF orientation, crops to 16:9 according to anchor,
    and saves to 3 resolution subdirectories (small_720p, medium_1080p, large_4k).
    """
    try:
        with Image.open(img_path) as img:
            # Fix orientation based on EXIF tag (critical for camera/phone photos)
            img = ImageOps.exif_transpose(img)
            
            # Ensure RGB mode (handles RGBA, grayscale, or CMYK safely)
            if img.mode != "RGB":
                img = img.convert("RGB")

            # 1. Crop to 16:9 using anchor
            cropped = crop_to_16_9(img, anchor=anchor)

            # File stem and extension
            filename = custom_filename if custom_filename else img_path.name
            # Normalize extension to lowercase .jpg
            base_name = Path(filename).stem + ".jpg"

            print(f"[PROCESS] '{img_path.name}' (original: {img.size} -> cropped 16:9 [{anchor}]: {cropped.size})")

            # 2. Resize and save for each resolution
            for res_name, (target_w, target_h) in RESOLUTIONS.items():
                res_dir = output_base_dir / res_name
                res_dir.mkdir(parents=True, exist_ok=True)
                
                out_path = res_dir / base_name
                resized = cropped.resize((target_w, target_h), resample=RESAMPLE_FILTER)
                resized.save(out_path, format="JPEG", quality=95)
                print(f"    --> Saved: {out_path} ({target_w}x{target_h})")

    except Exception as e:
        print(f"[ERROR] Failed processing '{img_path}': {e}", file=sys.stderr)


def auto_process_dataset(dataset_root: Path, standard_anchor: str = "center", challenge_anchor: str = "bottom"):
    """
    Automatically detects images in dataset/ and arranges them into standard and challenge folders:
    location1, location2, location3, challenge, etc.
    """
    print(f"=== Auto-processing dataset at: {dataset_root.resolve()} ===")
    print(f"[*] Standard anchor: '{standard_anchor}', Challenge anchor: '{challenge_anchor}' (sát đáy)")
    
    # 1. Process locations (location1, location2, location3)
    locations = sorted(glob.glob(str(dataset_root / "location*")))
    for loc_str in locations:
        loc_dir = Path(loc_str)
        if not loc_dir.is_dir():
            continue
        
        # Check for raw images directly under locationX
        raw_images = [p for p in loc_dir.iterdir() if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
        if raw_images:
            # Default raw images directly in locationX go to locationX/standard/
            target_out = loc_dir / "standard"
            print(f"\nProcessing raw images in {loc_dir.name} -> {loc_dir.name}/standard/ (anchor={standard_anchor}) ...")
            # Sort images to give consistent numbering: left=1.jpg, right=2.jpg (or keep names)
            raw_images.sort()
            for idx, img_p in enumerate(raw_images, 1):
                custom_name = f"{idx}.jpg"
                process_image(img_p, target_out, custom_filename=custom_name, anchor=standard_anchor)

        # Check for challenge subfolder inside locationX
        challenge_dir = loc_dir / "challenge"
        if challenge_dir.is_dir():
            chal_raw = [p for p in challenge_dir.iterdir() if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
            if chal_raw:
                chal_raw.sort()
                print(f"\nProcessing raw images in {loc_dir.name}/challenge/ (anchor={challenge_anchor}) ...")
                for idx, img_p in enumerate(chal_raw, 1):
                    process_image(img_p, challenge_dir, custom_filename=f"{idx}.jpg", anchor=challenge_anchor)

    # 2. Process top-level challenge directory if present
    top_challenge = dataset_root / "challenge"
    if top_challenge.is_dir():
        chal_images = [p for p in top_challenge.iterdir() if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
        if chal_images:
            chal_images.sort()
            print(f"\nProcessing top-level challenge directory -> dataset/challenge/ (anchor={challenge_anchor}) ...")
            for idx, img_p in enumerate(chal_images, 1):
                process_image(img_p, top_challenge, custom_filename=f"{idx}.jpg", anchor=challenge_anchor)

    print("\n=== Dataset resolution processing finished successfully! ===")


def main():
    parser = argparse.ArgumentParser(
        description="Crop images to 16:9 and resize to 720p, 1080p, and 4K."
    )
    parser.add_argument(
        "--auto", action="store_true",
        help="Automatically scan and process images in dataset/ directory."
    )
    parser.add_argument(
        "-i", "--input", type=str,
        help="Path to an input image or folder of images."
    )
    parser.add_argument(
        "-o", "--output", type=str,
        help="Base output directory (subfolders small_720p, medium_1080p, large_4k will be created)."
    )
    parser.add_argument(
        "--anchor", type=str, choices=["center", "bottom", "top"], default="center",
        help="Crop anchor for standard images: 'center' (default), 'bottom' (keeps bottom edge), or 'top'."
    )
    parser.add_argument(
        "--challenge_anchor", type=str, choices=["center", "bottom", "top"], default="bottom",
        help="Crop anchor for challenge images in --auto mode (default: 'bottom')."
    )
    parser.add_argument(
        "--dataset_dir", type=str, default="dataset",
        help="Root path of dataset (default: 'dataset')."
    )

    args = parser.parse_args()

    if args.auto or (not args.input and not args.output):
        dataset_path = Path(args.dataset_dir)
        if not dataset_path.exists():
            print(f"Error: Dataset directory '{dataset_path}' not found.", file=sys.stderr)
            sys.exit(1)
        auto_process_dataset(dataset_path, standard_anchor=args.anchor, challenge_anchor=args.challenge_anchor)
    else:
        if not args.input or not args.output:
            parser.print_help()
            sys.exit(1)

        in_path = Path(args.input)
        out_path = Path(args.output)

        if in_path.is_file():
            process_image(in_path, out_path, anchor=args.anchor)
        elif in_path.is_dir():
            images = [p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
            if not images:
                print(f"No image files found in {in_path}.")
                return
            images.sort()
            for img_p in images:
                process_image(img_p, out_path, anchor=args.anchor)
        else:
            print(f"Error: Input path '{in_path}' does not exist.", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
