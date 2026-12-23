#!/usr/bin/env python3
"""
Multi-Font Character Generator for miniAI
Generates training data with multiple fonts, sizes, and augmentation.

This enables the neural network to generalize to any font/size.
"""

from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
import string
import os
import sys
import random
import math
import concurrent.futures
import functools
import glob
import hashlib
import json

# ============================================================================
# Configuration
# ============================================================================

# Well above the network's grid (8x8 or 16x16): miniAI shrinks every glyph itself, and images
# rendered this small are blurrier than the characters found in real phrases.
IMG_SIZE = 48
SMALL_SHARE = 0.5       # share of the varied images drawn at screen-text sizes
SMALL_SIZES = (12, 32)  # image size in pixels for those
FONT_DIR = "IO/fonts"   # filled by tools/downloadFonts.py
MARGIN_RATIO = 0.85
OUTPUT_DIR = "IO/images/alphanumericPNG"
DIGITS_OUTPUT_DIR = "IO/images/digitsPNG"

CHARS = string.ascii_uppercase + string.ascii_lowercase + string.digits
DIGITS_ONLY = string.digits

# List of fonts to try (system fonts vary by OS). Deliberately spans several
# style families (sans/serif/mono/casual/display) and weights/slants
# (regular/bold/italic) so the network sees real typographic variation instead
# of one font rendered many times.
FONT_CANDIDATES = [
    # === Sans-serif: regular / bold / italic ===
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Arial_Italic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Verdana.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Trebuchet_MS.ttf",
    # === Serif: regular / bold / italic ===
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Georgia.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    # === Monospace: regular / bold ===
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Courier_New.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    # === Casual / display (real-world "unusual" styles) ===
    "/usr/share/fonts/truetype/msttcorefonts/Comic_Sans_MS.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Impact.ttf",
    # === freefont fallback family ===
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
    # === Other Linux distro paths (kept for portability) ===
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu[wdth,wght].ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono[wght].ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/droid/DroidSans.ttf",
    "/usr/share/fonts/truetype/roboto/Roboto-Regular.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Regular.ttf",
    # === macOS fonts ===
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Times.ttc",
    "/System/Library/Fonts/Menlo.ttc",
    "/Library/Fonts/Arial.ttf",
    "/Library/Fonts/Verdana.ttf",
    "/Library/Fonts/Georgia.ttf",
    # === Windows fonts ===
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/verdana.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/comic.ttf",
    # === Fallbacks (truetype name search) ===
    "arial.ttf",
    "Arial.ttf",
    "DejaVuSans.ttf",
    "LiberationSans-Regular.ttf",
]

# ============================================================================
# Font Discovery
# ============================================================================

def discover_fonts(max_fonts=50):
    """Find available fonts on the system."""
    available = []
    seen = set()
    
    for font_path in FONT_CANDIDATES + sorted(glob.glob(os.path.join(FONT_DIR, "*.ttf"))):
        try:
            # The same font can be listed under several paths and names
            face = ImageFont.truetype(font_path, 12).getname()
            if face in seen:
                continue
            seen.add(face)
            available.append(font_path)
            if len(available) >= max_fonts:
                break
        except (OSError, IOError):
            continue
    
    if not available:
        print("Warning: No TrueType fonts found, using default font")
        return [None]  # Will use Pillow's default
    
    print(f"Found {len(available)} fonts:")
    for i, f in enumerate(available[:10]):
        print(f"  {i+1}. {os.path.basename(f) if f else 'default'}")
    if len(available) > 10:
        print(f"  ... and {len(available) - 10} more")
    
    return available

@functools.lru_cache(maxsize=4096)
def load_font(font_path, size, weight=None):
    """Load a font at specified size. weight applies to variable fonts that have it."""
    if font_path is None:
        return ImageFont.load_default()
    try:
        font = ImageFont.truetype(font_path, size)
    except (OSError, IOError):
        return ImageFont.load_default()
    axes = weight_axes(font_path) if weight is not None else None
    if axes:
        font.set_variation_by_axes([min(max(weight, low), high) if name == "Weight" else default
                                    for name, low, default, high in axes])
    return font

@functools.lru_cache(maxsize=None)
def weight_axes(font_path):
    """Axes of a variable font with adjustable weight, otherwise None."""
    try:
        axes = [(a["name"].decode() if isinstance(a["name"], bytes) else a["name"], a["minimum"], a["default"], a["maximum"])
                for a in ImageFont.truetype(font_path, 12).get_variation_axes()]
    except (OSError, NotImplementedError):
        return None
    return axes if any(a[0] == "Weight" for a in axes) else None

# ============================================================================
# Augmentation Functions
# ============================================================================

def add_noise(img, intensity=0.05):
    """Add salt and pepper noise."""
    pixels = img.load()
    width, height = img.size
    
    for _ in range(int(width * height * intensity)):
        x = random.randint(0, width - 1)
        y = random.randint(0, height - 1)
        pixels[x, y] = 255 if random.random() > 0.5 else 0
    
    return img

def slight_rotation(img, max_angle=5):
    """Apply slight rotation."""
    angle = random.uniform(-max_angle, max_angle)
    return img.rotate(angle, fillcolor=255, resample=Image.BILINEAR)

def slight_scale(img, scale_range=(0.9, 1.1)):
    """Slight scale variation."""
    scale = random.uniform(*scale_range)
    width, height = img.size
    new_size = (int(width * scale), int(height * scale))
    
    scaled = img.resize(new_size, Image.BILINEAR)
    
    # Center back to original size
    result = Image.new("L", (width, height), 255)
    paste_x = (width - new_size[0]) // 2
    paste_y = (height - new_size[1]) // 2
    result.paste(scaled, (paste_x, paste_y))
    
    return result

def slight_translate(img, max_pixels=1):
    """Slight translation."""
    tx = random.randint(-max_pixels, max_pixels)
    ty = random.randint(-max_pixels, max_pixels)
    return img.transform(img.size, Image.AFFINE, (1, 0, -tx, 0, 1, -ty), fillcolor=255)

def apply_blur(img, radius=0.5):
    """Apply slight blur."""
    return img.filter(ImageFilter.GaussianBlur(radius=radius))

def vary_thickness(img, thickness_adjust=0):
    """Adjust stroke thickness using erosion/dilation."""
    if thickness_adjust > 0:
        # Make thicker (dilate)
        return img.filter(ImageFilter.MinFilter(3))
    elif thickness_adjust < 0:
        # Make thinner (erode), unless that would erase thin strokes
        thin = img.filter(ImageFilter.MaxFilter(3))
        return thin if thin.getextrema()[0] < 100 else img
    return img

def augment_image(img, intensity="medium"):
    """Apply random augmentations based on intensity level."""
    if intensity == "none":
        return img
    
    result = img.copy()
    
    if intensity in ("light", "medium", "heavy"):
        if random.random() < 0.5:
            result = slight_rotation(result, max_angle=3 if intensity == "light" else 5)
        if random.random() < 0.3:
            result = slight_translate(result, max_pixels=1)
    
    if intensity in ("medium", "heavy"):
        if random.random() < 0.3:
            result = slight_scale(result, (0.95, 1.05))
        if random.random() < 0.2:
            result = add_noise(result, intensity=0.02)
    
    if intensity == "heavy":
        if random.random() < 0.3:
            result = apply_blur(result, radius=0.3)
        if random.random() < 0.2:
            thick = random.choice([-1, 0, 1])
            result = vary_thickness(result, thick)
    
    return result

# ============================================================================
# Character Rendering
# ============================================================================

def render_character(ch, img_size, font_path, augment_level="medium", margin_ratio=None, weight=None):
    """Render a single character with specified font, size, and augmentation."""
    if margin_ratio is None:
        margin_ratio = MARGIN_RATIO

    img = Image.new("L", (img_size, img_size), 255)
    draw = ImageDraw.Draw(img)

    # Find the largest font size that fits within margin_ratio of the canvas.
    # Varying margin_ratio per-sample (see generate_dataset) gives the network
    # real scale diversity instead of every glyph filling the canvas identically.
    font_size = img_size
    font = None

    while font_size > 4:
        font = load_font(font_path, font_size, weight)
        bbox = draw.textbbox((0, 0), ch, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]

        if w <= img_size * margin_ratio and h <= img_size * margin_ratio:
            break
        font_size -= 1

    if font is None:
        font = load_font(font_path, img_size // 2)
        bbox = draw.textbbox((0, 0), ch, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
    
    # Center text
    x = (img_size - w) // 2 - bbox[0]
    y = (img_size - h) // 2 - bbox[1]
    
    draw.text((x, y), ch, fill=0, font=font)
    
    # Apply augmentation
    img = augment_image(img, augment_level)
    
    return img

# ============================================================================
# Dataset Generation
# ============================================================================

def generate_character(ch, output_dir, img_size, variants, fonts, augment_level, margin_range, seed):
    """Write every image of one character. Its own seed makes the result independent of the others."""
    random.seed(f"{seed}-{ch}")
    char_dir = os.path.join(output_dir, ch)
    os.makedirs(char_dir, exist_ok=True)

    # Clear any stale images from a previous generation run (different font
    # list/naming) so the class doesn't end up with a mix of old + new files.
    for stale in glob.glob(os.path.join(char_dir, "*.png")):
        os.remove(stale)

    for v in range(variants):
        font_path = fonts[v % len(fonts)] if v < len(fonts) else random.choice(fonts)
        font_name = os.path.splitext(os.path.basename(font_path))[0] if font_path else "default"

        # First pass through each font is rendered clean (no augmentation, max margin) so every
        # font contributes at least one crisp sample; the rest vary in scale, weight and quality.
        size, margin_ratio, level, weight = img_size, MARGIN_RATIO, "none", None
        if v >= len(fonts):
            margin_ratio = random.uniform(*margin_range)
            weight = random.uniform(300, 800)
            if random.random() < SMALL_SHARE:
                # Drawn small, like text on a screen: blurry edges, thin strokes
                size = random.randint(*SMALL_SIZES)
            else:
                level = augment_level
        img = render_character(ch, size, font_path, level, margin_ratio, weight)
        img.save(os.path.join(char_dir, f"{font_name}_{v}.png"))
    return variants

def generate_dataset(chars, output_dir, img_size, num_variants_per_char=1,
                     fonts=None, augment_level="medium",
                     margin_range=(0.65, 0.95), seed=1, jobs=1):
    """Generate complete dataset with multiple fonts, sizes, and augmentations.

    Writes one subdirectory per character (output_dir/<char>/FontName_N.png),
    which is the layout Dataset.c's datasetCreatePNG scans for.
    """
    os.makedirs(output_dir, exist_ok=True)
    if not fonts:
        fonts = [None]  # Default font only
    with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
        work = [pool.submit(generate_character, ch, output_dir, img_size, num_variants_per_char,
                            fonts, augment_level, margin_range, seed) for ch in chars]
        return sum(w.result() for w in work)

def write_manifest(output_dir, args, chars, fonts, total):
    """Record what produced the dataset. Same seed + same fonts = same images."""
    def describe(path):
        if path is None:
            return {"name": "default"}
        entry = {"name": os.path.basename(path)}
        if os.path.exists(path):
            with open(path, "rb") as f:
                entry["sha256"] = hashlib.sha256(f.read()).hexdigest()
        return entry

    manifest = {
        "seed": args.seed,
        "size": args.size,
        "variants": args.variants,
        "augment": args.augment,
        "chars": chars,
        "images": total,
        "pillow": Image.__version__,
        "fonts": [describe(f) for f in fonts],
    }
    with open(os.path.join(output_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

# ============================================================================
# Main
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate multi-font training data for miniAI"
    )
    parser.add_argument("--output", "-o", default=None,
                        help=f"Output directory (default: {OUTPUT_DIR}, or {DIGITS_OUTPUT_DIR} with --digits-only)")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed (same seed and fonts give the same images)")
    parser.add_argument("--size", "-s", type=int, default=IMG_SIZE,
                        help="Image size (pixels)")
    parser.add_argument("--variants", "-v", type=int, default=200,
                        help="Number of variants per character")
    parser.add_argument("--max-fonts", "-f", type=int, default=1000,
                        help="Maximum number of fonts to use")
    parser.add_argument("--augment", "-a", choices=["none", "light", "medium", "heavy"],
                        default="heavy", help="Augmentation intensity")
    parser.add_argument("--jobs", "-j", type=int, default=min(8, os.cpu_count() or 1),
                        help="Characters to render at the same time (does not change the images)")
    parser.add_argument("--digits-only", "-d", action="store_true",
                        help="Generate only digits (0-9)")
    
    args = parser.parse_args()
    random.seed(args.seed)
    
    # Discover available fonts
    print("Discovering fonts...")
    fonts = discover_fonts(max_fonts=args.max_fonts)
    
    # Select character set
    chars = DIGITS_ONLY if args.digits_only else CHARS
    output_dir = args.output or (DIGITS_OUTPUT_DIR if args.digits_only else OUTPUT_DIR)
    
    print(f"\nGenerating {len(chars)} characters...")
    print(f"  Size: {args.size}x{args.size}")
    print(f"  Variants per char: {args.variants}")
    print(f"  Fonts: {len(fonts)}")
    print(f"  Augmentation: {args.augment}")
    print(f"  Output: {output_dir}")
    print()
    
    total = generate_dataset(
        chars=chars,
        output_dir=output_dir,
        img_size=args.size,
        num_variants_per_char=args.variants,
        fonts=fonts,
        augment_level=args.augment,
        seed=args.seed,
        jobs=args.jobs
    )
    write_manifest(output_dir, args, chars, fonts, total)
    
    print(f"\nGenerated {total} images in '{output_dir}'")
    print("\nTo train with this data:")
    print("  ./miniAI train --data" + (" --dataset digits" if args.digits_only else ""))

if __name__ == "__main__":
    main()
