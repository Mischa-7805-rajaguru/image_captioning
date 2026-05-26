"""
Image Captioning — 100% Local, No API Key Required
====================================================
Uses Salesforce BLIP (Bootstrapping Language-Image Pre-training) model
to generate captions entirely on your own machine. No internet needed
after the first model download (~1 GB, cached automatically).

Models available:
  blip-base   — faster, lighter  (~990 MB)   [default]
  blip-large  — more descriptive (~1.9 GB)

Requirements:
    pip install transformers torch torchvision pillow

Usage:
    # Caption a single image
    python image_captioning.py --image photo.jpg

    # Caption all images in a folder
    python image_captioning.py --folder ./my_photos

    # Use the larger, more descriptive model
    python image_captioning.py --image photo.jpg --model large

    # Conditional captioning (guide the output with a prompt)
    python image_captioning.py --image photo.jpg --prompt "a photo of"

    # Save results to JSON or CSV
    python image_captioning.py --folder ./photos --output results.json
    python image_captioning.py --folder ./photos --output results.csv

    # Show each image and its caption in a popup window
    python image_captioning.py --image photo.jpg --show

    # Adjust caption length
    python image_captioning.py --image photo.jpg --min-length 20 --max-length 100
"""

import os
import sys
import json
import csv
import time
import argparse
from pathlib import Path
from datetime import datetime

# ── dependency checks ────────────────────────────────────────
try:
    import torch
except ImportError:
    print("[ERROR] PyTorch not found.  Run:  pip install torch torchvision")
    sys.exit(1)

try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
except ImportError:
    print("[ERROR] transformers not found.  Run:  pip install transformers")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("[ERROR] Pillow not found.  Run:  pip install pillow")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────

MODELS = {
    "base":  "Salesforce/blip-image-captioning-base",
    "large": "Salesforce/blip-image-captioning-large",
}

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".gif"}


# ─────────────────────────────────────────────────────────────
# CAPTIONING ENGINE
# ─────────────────────────────────────────────────────────────

class LocalImageCaptioner:
    """
    Generates image captions using BLIP, fully offline after first download.

    Parameters
    ----------
    model_size : str
        'base' (default, fast) or 'large' (more descriptive).
    device : str or None
        'cuda', 'cpu', or None (auto-detect).
    min_length : int
        Minimum caption length in tokens.
    max_length : int
        Maximum caption length in tokens.
    num_beams : int
        Beam search width — higher = better quality but slower.
    """

    def __init__(self,
                 model_size="base",
                 device=None,
                 min_length=10,
                 max_length=50,
                 num_beams=4):

        if model_size not in MODELS:
            raise ValueError(f"model_size must be 'base' or 'large', got '{model_size}'")

        self.model_name = MODELS[model_size]
        self.min_length = min_length
        self.max_length = max_length
        self.num_beams  = num_beams

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self._model     = None
        self._processor = None

    # ── lazy load ────────────────────────────────────────────

    def _load(self):
        """Download (first time only) and load model into memory."""
        if self._model is not None:
            return

        print(f"Loading BLIP model: {self.model_name}")
        print(f"Device : {self.device}  (first run downloads ~1 GB, cached after)")
        t0 = time.time()

        self._processor = BlipProcessor.from_pretrained(self.model_name)
        self._model = BlipForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self._model.eval()

        print(f"Model ready in {time.time() - t0:.1f}s\n")

    # ── single image ─────────────────────────────────────────

    def caption(self, image_path, prompt=None):
        """
        Generate a caption for one image.

        Parameters
        ----------
        image_path : str or Path
        prompt : str or None
            Optional text to guide the caption, e.g. "a photo of"

        Returns
        -------
        dict : filename, caption, prompt, metadata, timestamp
        """
        path = Path(image_path)

        if not path.exists():
            return {"error": f"File not found: {path}", "filename": path.name}

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return {"error": f"Unsupported format: {path.suffix}", "filename": path.name}

        self._load()

        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            return {"error": f"Cannot open image: {e}", "filename": path.name}

        caption_text = self._generate(image, prompt)
        meta         = self._image_meta(path, image)

        return {
            "filename":  path.name,
            "caption":   caption_text,
            "prompt":    prompt or "",
            "metadata":  meta,
            "timestamp": datetime.now().isoformat(),
        }

    def _generate(self, image, prompt):
        """Run BLIP inference and return the caption string."""
        if prompt:
            inputs = self._processor(image, prompt, return_tensors="pt").to(self.device)
        else:
            inputs = self._processor(image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                min_length=self.min_length,
                max_length=self.max_length,
                num_beams=self.num_beams,
                repetition_penalty=1.3,
                length_penalty=1.0,
            )

        return self._processor.decode(output_ids[0], skip_special_tokens=True).strip()

    # ── batch folder ─────────────────────────────────────────

    def caption_folder(self, folder_path, prompt=None):
        """Caption every supported image in a folder."""
        folder = Path(folder_path)
        if not folder.is_dir():
            raise ValueError(f"Not a directory: {folder}")

        images = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        if not images:
            print(f"[WARN] No supported images found in '{folder}'")
            return []

        self._load()
        print(f"Found {len(images)} image(s) in '{folder}'\n")

        results = []
        for i, img_path in enumerate(images, 1):
            print(f"[{i}/{len(images)}] {img_path.name}", end="  ->  ", flush=True)
            t0     = time.time()
            result = self.caption(img_path, prompt=prompt)
            elapsed = time.time() - t0

            if "error" in result:
                print(f"ERROR: {result['error']}")
            else:
                print(f"{result['caption']}  ({elapsed:.1f}s)")

            results.append(result)

        return results

    @staticmethod
    def _image_meta(path, image):
        return {
            "filename": path.name,
            "format":   path.suffix.upper().lstrip("."),
            "width":    image.width,
            "height":   image.height,
            "mode":     image.mode,
            "size_kb":  round(path.stat().st_size / 1024, 1),
        }


# ─────────────────────────────────────────────────────────────
# DISPLAY POPUP
# ─────────────────────────────────────────────────────────────

def show_image_with_caption(image_path, caption):
    """Open a popup window showing the image and its caption."""
    try:
        import tkinter as tk
        from PIL import ImageTk

        path  = Path(image_path)
        image = Image.open(path).convert("RGB")
        image.thumbnail((800, 600), Image.LANCZOS)

        root = tk.Tk()
        root.title(f"Caption — {path.name}")

        photo = ImageTk.PhotoImage(image)
        tk.Label(root, image=photo).pack(pady=10)
        tk.Label(
            root,
            text=caption,
            wraplength=image.width,
            font=("Helvetica", 12),
            fg="#333333",
            padx=20,
            pady=10,
        ).pack()
        root.mainloop()

    except ImportError:
        print("[WARN] tkinter not available — cannot show popup.")
        print(f"  Caption: {caption}")


# ─────────────────────────────────────────────────────────────
# SAVE RESULTS
# ─────────────────────────────────────────────────────────────

def save_results(results, output_path):
    """Save caption results to JSON or CSV."""
    out = Path(output_path)
    ext = out.suffix.lower()

    if ext == ".json":
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n[SAVED] JSON -> {out}")

    elif ext == ".csv":
        fieldnames = ["filename", "caption", "prompt",
                      "width", "height", "size_kb", "timestamp"]
        rows = []
        for r in results:
            meta = r.get("metadata", {})
            rows.append({
                "filename":  r.get("filename", ""),
                "caption":   r.get("caption", r.get("error", "")),
                "prompt":    r.get("prompt", ""),
                "width":     meta.get("width", ""),
                "height":    meta.get("height", ""),
                "size_kb":   meta.get("size_kb", ""),
                "timestamp": r.get("timestamp", ""),
            })
        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n[SAVED] CSV -> {out}")

    else:
        out_json = str(out) + ".json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n[SAVED] JSON -> {out_json}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Local Image Captioning with BLIP (no API key needed)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image",  metavar="PATH",
                     help="Path to a single image file.")
    src.add_argument("--folder", metavar="DIR",
                     help="Path to a folder of images (batch mode).")

    parser.add_argument("--model",  default="base", choices=["base", "large"],
                        help="BLIP model: base (fast, ~1GB) or large (better, ~2GB). Default: base.")
    parser.add_argument("--prompt", metavar="TEXT", default=None,
                        help="Optional text prompt, e.g. 'a photo of a'.")
    parser.add_argument("--output", metavar="FILE",
                        help="Save results to .json or .csv file.")
    parser.add_argument("--show",   action="store_true",
                        help="Show each image + caption in a popup window.")
    parser.add_argument("--min-length", type=int, default=10,
                        help="Minimum caption tokens (default: 10).")
    parser.add_argument("--max-length", type=int, default=50,
                        help="Maximum caption tokens (default: 50).")
    parser.add_argument("--num-beams", type=int, default=4,
                        help="Beam search width, higher = better (default: 4).")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda"],
                        help="Force device. Default: auto-detect.")

    args = parser.parse_args()

    captioner = LocalImageCaptioner(
        model_size=args.model,
        device=args.device,
        min_length=args.min_length,
        max_length=args.max_length,
        num_beams=args.num_beams,
    )

    print("=" * 55)
    print("  IMAGE CAPTIONING  —  BLIP  (fully local, no API)")
    print("=" * 55)
    print(f"  Model      : BLIP-{args.model}")
    print(f"  Beam width : {args.num_beams}")
    if args.prompt:
        print(f"  Prompt     : {args.prompt}")

    results = []

    if args.image:
        print(f"\nCaptioning: {args.image}\n")
        result = captioner.caption(args.image, prompt=args.prompt)
        if "error" in result:
            print(f"  [ERROR] {result['error']}")
        else:
            meta = result.get("metadata", {})
            if meta.get("width"):
                print(f"  Size    : {meta['width']} x {meta['height']} px  |  {meta['size_kb']} KB")
            print(f"  Caption : {result['caption']}")
        results = [result]

        if args.show and "error" not in result:
            show_image_with_caption(args.image, result["caption"])

    elif args.folder:
        results = captioner.caption_folder(args.folder, prompt=args.prompt)

        if args.show:
            for r in results:
                if "error" not in r:
                    show_image_with_caption(Path(args.folder) / r["filename"], r["caption"])

        print(f"\n[DONE] Captioned {len(results)} image(s).")

    if args.output and results:
        save_results(results, args.output)

    return results


# ─────────────────────────────────────────────────────────────
# CONVENIENCE FUNCTIONS  (import in your own scripts)
# ─────────────────────────────────────────────────────────────

def caption_image(image_path, prompt=None, model_size="base"):
    """
    One-liner: returns just the caption string.

    Example:
        from image_captioning import caption_image
        print(caption_image("dog.jpg"))
        # -> 'a brown dog sitting on a green grass field'
    """
    c = LocalImageCaptioner(model_size=model_size)
    r = c.caption(image_path, prompt=prompt)
    if "error" in r:
        raise RuntimeError(r["error"])
    return r["caption"]


def caption_folder(folder_path, prompt=None, model_size="base"):
    """
    Batch caption all images in a folder. Returns list of result dicts.

    Example:
        from image_captioning import caption_folder
        results = caption_folder("./photos")
        for r in results:
            print(r["filename"], "->", r["caption"])
    """
    c = LocalImageCaptioner(model_size=model_size)
    return c.caption_folder(folder_path, prompt=prompt)


# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
