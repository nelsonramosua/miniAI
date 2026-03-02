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

# ============================================================================
# Configuration
# ============================================================================

IMG_SIZE = 16
MARGIN_RATIO = 0.85
OUTPUT_DIR = "IO/images/alphanumericPNG"
DIGITS_OUTPUT_DIR = "IO/images/digitsPNG"

CHARS = string.ascii_uppercase + string.ascii_lowercase + string.digits
DIGITS_ONLY = string.digits

# List of fonts to try (system fonts vary by OS)
# Order: Most reliable first
FONT_CANDIDATES = [
    # === Linux system fonts ===
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoMono-Regular.ttf",
    "/usr/share/fonts/truetype/droid/DroidSans.ttf",
    "/usr/share/fonts/truetype/roboto/Roboto-Regular.ttf",
    "/usr/share/fonts/truetype/lato/Lato-Regular.ttf",
    "/usr/share/fonts/truetype/open-sans/OpenSans-Regular.ttf",
    # === macOS fonts ===
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Times.ttc",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/Library/Fonts/Arial.ttf",
    "/Library/Fonts/Verdana.ttf",
    "/Library/Fonts/Georgia.ttf",
    # === Windows fonts ===
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/verdana.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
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
    
    for font_path in FONT_CANDIDATES:
        try:
            ImageFont.truetype(font_path, 12)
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

def load_font(font_path, size):
    """Load a font at specified size."""
    if font_path is None:
        return ImageFont.load_default()
    try:
        return ImageFont.truetype(font_path, size)
    except (OSError, IOError):
        return ImageFont.load_default()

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
        # Make thinner (erode)
        return img.filter(ImageFilter.MaxFilter(3))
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

def render_character(ch, img_size, font_path, augment_level="medium"):
    """Render a single character with specified font and augmentation."""
    img = Image.new("L", (img_size, img_size), 255)
    draw = ImageDraw.Draw(img)
    
    # Find the largest font size that fits
    font_size = img_size
    font = None
    
    while font_size > 4:
        font = load_font(font_path, font_size)
        bbox = draw.textbbox((0, 0), ch, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        
        if w <= img_size * MARGIN_RATIO and h <= img_size * MARGIN_RATIO:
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
    
    # Apply disambiguation hacks for problematic characters
    img = apply_disambiguation(img, ch, img_size, draw)
    
    # Apply augmentation
    img = augment_image(img, augment_level)
    
    return img

def apply_disambiguation(img, ch, img_size, draw=None):
    """Apply disambiguation hacks for visually similar characters."""
    # Recreate draw if not provided
    if draw is None:
        draw = ImageDraw.Draw(img)
    
    cx = img_size // 2
    mid = img_size // 2
    
    # I - add serifs
    if ch == "I":
        draw.rectangle((cx - 1, 2, cx + 1, img_size - 3), fill=0)
        draw.rectangle((3, 1, img_size - 4, 3), fill=0)
        draw.rectangle((3, img_size - 4, img_size - 4, img_size - 2), fill=0)
    
    # i - wider stem
    if ch == "i":
        draw.rectangle((cx - 1, 2, cx + 1, 4), fill=0)
        draw.rectangle((cx - 1, 5, cx + 1, img_size - 3), fill=0)
    
    # O vs 0 - zero gets a slash
    if ch == "0":
        for i in range(img_size - 8):
            draw.point((4 + i, img_size - 5 - i), fill=0)
            draw.point((5 + i, img_size - 5 - i), fill=0)
    
    # 1 - add base serif and top flag
    if ch == "1":
        draw.rectangle((cx - 3, img_size - 4, cx + 3, img_size - 2), fill=0)
        draw.rectangle((cx - 3, 2, cx - 1, 4), fill=0)
    
    # l (lowercase L) - curved bottom
    if ch == "l":
        draw.rectangle((cx, img_size - 5, cx + 3, img_size - 3), fill=0)
    
    return img

# ============================================================================
# Dataset Generation
# ============================================================================

def generate_dataset(chars, output_dir, img_size, num_variants_per_char=1, 
                     fonts=None, augment_level="medium"):
    """Generate complete dataset with multiple fonts and augmentations."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    if fonts is None or len(fonts) == 0:
        fonts = [None]  # Default font only
    
    total_images = 0
    
    for ch in chars:
        # Generate base image with first/primary font
        primary_font = fonts[0]
        base_img = render_character(ch, img_size, primary_font, "none")
        
        # Save primary image (used for training)
        if img_size == 16:
            filename = f"{ord(ch):03d}_{ch}.png"
        else:
            filename = f"{ch}.png"
        
        filepath = os.path.join(output_dir, filename)
        base_img.save(filepath)
        total_images += 1
        
        # Generate variants with different fonts and augmentations
        if num_variants_per_char > 1:
            variants_dir = os.path.join(output_dir, "variants")
            os.makedirs(variants_dir, exist_ok=True)
            
            for v in range(1, num_variants_per_char):
                # Pick a random font
                font = random.choice(fonts)
                
                # Render with augmentation
                var_img = render_character(ch, img_size, font, augment_level)
                
                var_filename = f"{ord(ch):03d}_{ch}_v{v}.png"
                var_filepath = os.path.join(variants_dir, var_filename)
                var_img.save(var_filepath)
                total_images += 1
    
    return total_images

# ============================================================================
# Main
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate multi-font training data for miniAI"
    )
    parser.add_argument("--output", "-o", default=OUTPUT_DIR,
                        help="Output directory")
    parser.add_argument("--size", "-s", type=int, default=IMG_SIZE,
                        help="Image size (pixels)")
    parser.add_argument("--variants", "-v", type=int, default=1,
                        help="Number of variants per character")
    parser.add_argument("--max-fonts", "-f", type=int, default=10,
                        help="Maximum number of fonts to use")
    parser.add_argument("--augment", "-a", choices=["none", "light", "medium", "heavy"],
                        default="medium", help="Augmentation intensity")
    parser.add_argument("--digits-only", "-d", action="store_true",
                        help="Generate only digits (0-9)")
    
    args = parser.parse_args()
    
    # Discover available fonts
    print("Discovering fonts...")
    fonts = discover_fonts(max_fonts=args.max_fonts)
    
    # Select character set
    chars = DIGITS_ONLY if args.digits_only else CHARS
    output_dir = DIGITS_OUTPUT_DIR if args.digits_only else args.output
    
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
        augment_level=args.augment
    )
    
    print(f"\nGenerated {total} images in '{output_dir}'")
    
    # Print usage hint
    print("\nTo train with multi-font data:")
    if args.variants > 1:
        print("  Copy variants to main directory or update Dataset.c to load them")
    print("  ./miniAI train --data")

if __name__ == "__main__":
    main()
