import cv2
import numpy as np
from pdf2image import convert_from_path
from PIL import Image
import pytesseract
import os
from collections import deque
import time
from pathlib import Path


DPI = 400

# --- Helpers ---------------------------------------------------

def rotate_any(img, angle_deg):
    """Rotate any angle (CCW positive)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def binarize_for_projection(gray):
    """Prepare image for projection profile skew detection."""
    inv = cv2.bitwise_not(gray)
    return cv2.adaptiveThreshold(inv, 255,
                                 cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, 31, 15)


def projection_score(img_bin):
    """Score based on row variance (more variance = worse alignment)."""
    proj = img_bin.mean(axis=1)
    return -proj.var()


def robust_deskew_angle(gray, search=5.0, step=0.2):
    """Projection sweep to find small skew angle."""
    bw = binarize_for_projection(gray)
    h, w = bw.shape
    center = (w/2, h/2)
    best_angle, best_score = 0.0, projection_score(bw)

    for a in np.arange(-search, search + 1e-9, step):
        if abs(a) < 0.1:
            continue
        M = cv2.getRotationMatrix2D(center, float(a), 1.0)
        rot = cv2.warpAffine(bw, M, (w, h),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        s = projection_score(rot)
        if s < best_score:
            best_score, best_angle = s, float(a)

    return best_angle if abs(best_angle) >= 0.5 else 0.0


def affine_osd_orientation(gray):
    """
    Use Tesseract OSD to detect coarse orientation (0/90/180/270).
    Returns angle (CCW positive).
    """
    inv = cv2.bitwise_not(gray)
    bw = cv2.adaptiveThreshold(inv, 255,
                               cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY, 31, 15)
    osd = pytesseract.image_to_osd(bw, output_type=pytesseract.Output.DICT)
    rot = int(osd.get("rotate", 0)) % 360  # clockwise correction

    if rot == 0:
        return 0
    elif rot == 90:
        return -90
    elif rot == 180:
        return -180
    elif rot == 270:
        return -270
    return 0


def correct_orientation(pil, page_num=1):
    max_iters=10               # hard cap on refinement passes
    coarse_min=0.8             # ignore OSD angles smaller than this (deg)
    fine_min=0.08              # ignore fine angles smaller than this (deg)
    max_total_rotation=60.0    # safety budget for total rotation (deg)
    timeout_s=4.0              # wall-clock guard (seconds)
    oscillation_tol=0.15       # if cumulative rotation repeats within this, stop

    """Deskew + orientation correction for a single page, with anti-stuck guards."""
    rgb = np.array(pil)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    t0 = time.monotonic()
    cumulative_rot = 0.0
    # Track the last few cumulative angles to detect ping-ponging
    rot_history = deque(maxlen=6)

    def _rotate_and_refresh(img_rgb, angle_deg):
        out = rotate_any(img_rgb, angle_deg)
        return out, cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)

    for it in range(1, max_iters + 1):
        if time.monotonic() - t0 > timeout_s:
            print(f"Page {page_num}: stopping early (timeout after {it-1} iterations)")
            break

        changed = False
        start_rot = cumulative_rot

        # --- Step 1: coarse orientation (OSD) ---
        try:
            coarse = float(affine_osd_orientation(gray))
        except Exception as e:
            print(f"Page {page_num}: coarse orientation failed: {e}")
            coarse = 0.0

        if abs(coarse) >= coarse_min:
            if abs(cumulative_rot + coarse) <= max_total_rotation:
                rgb, gray = _rotate_and_refresh(rgb, coarse)
                cumulative_rot += coarse
                print(f"Page {page_num}: OSD coarse rotation {coarse:.2f}° (iter {it})")
                changed = True
            else:
                print(f"Page {page_num}: coarse {coarse:.2f}° would exceed rotation budget; skipping.")

        # --- Step 2: fine deskew ---
        try:
            fine = float(robust_deskew_angle(gray, search=5.0, step=0.2))
        except Exception as e:
            print(f"Page {page_num}: fine deskew failed: {e}")
            fine = 0.0

        if abs(fine) >= fine_min:
            if abs(cumulative_rot + fine) <= max_total_rotation:
                rgb, gray = _rotate_and_refresh(rgb, fine)
                cumulative_rot += fine
                print(f"Page {page_num}: projection fine deskew {fine:.2f}° (iter {it})")
                changed = True
            else:
                print(f"Page {page_num}: fine {fine:.2f}° would exceed rotation budget; skipping.")

        # --- Stopping criteria ---
        rot_history.append(round(cumulative_rot, 3))

        # 1) No changes this pass -> converged
        if not changed:
            # If both steps produced only sub-threshold angles, we’re done
            break

        # 2) Oscillation / ping-pong detection: repeated cumulative angle (within tol)
        if len(rot_history) >= 4:
            # If we’ve seen basically the same cumulative angle a couple of times, stop
            if any(abs(cumulative_rot - prev) <= oscillation_tol for prev in list(rot_history)[:-1]):
                print(f"Page {page_num}: detected oscillation near {cumulative_rot:.2f}°; stopping.")
                break

        # 3) If the net change this iter is negligible, stop
        net_step = abs(cumulative_rot - start_rot)
        if net_step < fine_min:
            print(f"Page {page_num}: net step {net_step:.3f}° < {fine_min}°; stopping.")
            break

        # loop continues until guards trigger or max_iters reached

    if abs(cumulative_rot) > 0:
        print(f"Page {page_num}: total rotation applied {cumulative_rot:.2f}°")
    else:
        print(f"Page {page_num}: no rotation applied")

    return rgb



# ---------------------- Main pipeline ---------------------------
def preprocess_pdf(pdf_path: str, workdir: Path | None = None):
    """Enhance all pages of a PDF and save corrected PDF."""
    in_path = Path(pdf_path)

    if workdir:
        workdir.mkdir(parents=True, exist_ok=True)
        out_path = workdir / f"{in_path.stem}_preprocessed.pdf"
    else:
        out_path = in_path.with_name(f"{in_path.stem}_preprocessed.pdf")

    if out_path.exists():
        print(f"Output file {out_path} already exists. Skipping processing.")
        return out_path
    
    pages = convert_from_path(pdf_path, dpi=DPI)
    final_pils = []

    for i, pil in enumerate(pages, 1):

        # --- Step 0: deskew/orient ---
        rgb = correct_orientation(pil, page_num=i)
        page_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)

        # --- Step 1: denoise ---
        den = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)

        # --- Step 2: adaptive threshold ---
        bw = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, blockSize=25, C=6)

        # --- Step 3: combine denoised + binary ---
        combo = cv2.addWeighted(den, 0.9, bw, 0.3, 0)

        # Add combo to final PDF
        final_pils.append(Image.fromarray(combo))
        
    # Save final pdf
    final_pils[0].save(out_path, save_all=True, append_images=final_pils[1:])

    return out_path