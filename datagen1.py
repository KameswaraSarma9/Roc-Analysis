"""
datagen.py
-----------
ONE shared synthetic-data generator used by every stage of the pipeline
(capture, quality, liveness, matching, ROC evaluation).

There is no real phone or fingerprint dataset available in this environment,
so this module stands in for real captures. Each "person" gets a distinct
ridge orientation/frequency (like a real fingerprint's dominant ridge flow),
so that:
  - multiple captures of the SAME person are similar but not identical
    (small pose jitter)      -> genuine pairs for Assignment 2 / 5
  - captures of DIFFERENT people are structurally different
    (different orientation/frequency) -> impostor pairs for Assignment 2 / 5
  - defect variants (blur/dark/glare/partial) feed Assignment 4
  - print/screen spoof variants feed Assignment 3

FOR YOUR REAL SUBMISSION: replace this with actual phone photos. Every
downstream script here works unchanged on real images loaded with cv2.imread.
"""

import cv2
import numpy as np


def synth_finger(person_id, capture_seed=0, size=300, pose_jitter=True):
    """
    Renders one synthetic fingerprint-like image for a given identity.
    `person_id` controls the ridge orientation/frequency/skin tone (identity).
    `capture_seed` adds small pose jitter (rotation/shift/noise) to mimic
    a different capture of the SAME finger.
    """
    rng = np.random.RandomState(person_id * 1000 + capture_seed)

    # Identity-specific ridge parameters (fixed per person_id, not per capture)
    id_rng = np.random.RandomState(person_id)
    base_theta = id_rng.uniform(0, np.pi)          # dominant ridge orientation
    base_freq = id_rng.uniform(0.12, 0.22)         # ridge frequency (cycles/px)
    hue_shift = id_rng.uniform(-15, 15)            # slight skin-tone variation

    # Per-capture pose jitter (same person, different presentation)
    jitter_theta = base_theta + (rng.uniform(-0.06, 0.06) if pose_jitter else 0)
    jitter_freq = base_freq * (1 + (rng.uniform(-0.04, 0.04) if pose_jitter else 0))
    shift_x, shift_y = (rng.uniform(-8, 8), rng.uniform(-8, 8)) if pose_jitter else (0, 0)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    xx += shift_x
    yy += shift_y
    xr = xx * np.cos(jitter_theta) + yy * np.sin(jitter_theta)

    # Ridge pattern = sinusoidal plane wave (+ a curvature term so it isn't
    # perfectly straight lines, more fingerprint-like) inside an oval mask
    curvature = 0.0006 * ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) ** 0.5
    ridges = np.sin(2 * np.pi * jitter_freq * xr + curvature * np.sin(jitter_theta * 3))
    ridges = (ridges + 1) / 2  # 0..1

    center = (size // 2, size // 2)
    axes = (int(size * 0.30), int(size * 0.40))
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

    gray = (60 + ridges * 150).astype(np.uint8)
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)

    # Tint toward a skin tone + small per-person hue shift
    skin_tint = np.array([0.55, 0.72, 1.0]) * (1 + hue_shift / 200.0)
    img = img * skin_tint
    img = np.clip(img, 0, 255).astype(np.uint8)

    bg = np.full_like(img, 35)
    out = np.where(mask[..., None] > 0, img, bg)

    noise = rng.randint(-6, 6, out.shape, dtype=np.int16)
    out = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return out, mask


def apply_defect(image_bgr, defect=None):
    """Quality defects for Assignment 4 (reused from the earlier quality demo)."""
    img = image_bgr.copy()
    if defect is None or defect == "good":
        return img
    if defect == "blurry":
        return cv2.GaussianBlur(img, (25, 25), 12)
    if defect == "dark":
        return np.clip(img.astype(np.float32) * 0.28, 0, 255).astype(np.uint8)
    if defect == "glare":
        cv2.circle(img, (img.shape[1] // 2 + 20, img.shape[0] // 2 - 20), 60, (250, 250, 250), -1)
        return img
    if defect == "partial":
        h, w = img.shape[:2]
        crop = img[: h // 2, : w // 2]
        canvas = np.full_like(img, 35)
        canvas[: h // 2, : w // 2] = crop
        return canvas
    raise ValueError(f"unknown defect: {defect}")


def apply_spoof(image_bgr, spoof_type):
    """
    Presentation-attack simulation for Assignment 3 (PAD).
      "print"  -> halftone dot-matrix + paper texture + desaturation + slight blur
      "screen" -> moire/scanline pattern + backlight clipping + colour shift
    """
    img = image_bgr.astype(np.float32)
    h, w = img.shape[:2]

    if spoof_type == "print":
        yy, xx = np.mgrid[0:h, 0:w]
        dot_period = 5
        halftone = (np.sin(2 * np.pi * xx / dot_period) * np.sin(2 * np.pi * yy / dot_period))
        img = img * (0.82 + 0.18 * (halftone[..., None] > 0))
        gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        desat = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR).astype(np.float32)
        img = 0.55 * img + 0.45 * desat  # paper reproduction loses saturation
        img = cv2.GaussianBlur(img.astype(np.uint8), (3, 3), 1.0).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    if spoof_type == "screen":
        yy, xx = np.mgrid[0:h, 0:w]
        # Subpixel/moire grid: a genuine screen-replay attack shows this
        # fine periodic pattern that a live finger never does.
        grid = (0.85 + 0.15 * np.sin(2 * np.pi * xx / 3.2)) * \
               (0.85 + 0.15 * np.sin(2 * np.pi * yy / 3.2))
        img = img * grid[..., None]
        img = np.clip(img * 1.15 - 10, 0, 255)  # backlight contrast/clipping

        gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        desat = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR).astype(np.float32)
        img = 0.75 * img + 0.25 * desat  # screens don't reproduce full skin saturation either
        img = cv2.GaussianBlur(img.astype(np.uint8), (3, 3), 0.8).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    raise ValueError(f"unknown spoof_type: {spoof_type}")


def make_dataset(out_dir, n_people=12, n_captures=3, seed=0):
    """
    Builds the full synthetic dataset used across assignments 2, 3, and 5:
      out_dir/matching/person_XX/capture_Y.jpg   (clean captures, for matching/ROC)
      out_dir/liveness/live/*.jpg  and  out_dir/liveness/spoof/*.jpg
      out_dir/quality/<defect>_N.jpg
    """
    import os
    np.random.seed(seed)

    match_dir = os.path.join(out_dir, "matching")
    live_dir = os.path.join(out_dir, "liveness", "live")
    spoof_dir = os.path.join(out_dir, "liveness", "spoof")
    quality_dir = os.path.join(out_dir, "quality")
    for d in (match_dir, live_dir, spoof_dir, quality_dir):
        os.makedirs(d, exist_ok=True)

    for pid in range(n_people):
        pdir = os.path.join(match_dir, f"person_{pid:02d}")
        os.makedirs(pdir, exist_ok=True)
        for cap in range(n_captures):
            img, _ = synth_finger(pid, capture_seed=cap)
            cv2.imwrite(os.path.join(pdir, f"capture_{cap+1}.jpg"), img)

    # Liveness set: use a broader spread of synthetic identities/poses as
    # "live", then spoof-transform copies of them (print / screen alternating).
    n_liveness = 40
    live_count = 0
    for i in range(n_liveness):
        pid = 1000 + i  # separate identity space from the matching set
        img, _ = synth_finger(pid, capture_seed=i, pose_jitter=True)
        cv2.imwrite(os.path.join(live_dir, f"live_{i:02d}.jpg"), img)
        live_count += 1
        spoof_type = "print" if i % 2 == 0 else "screen"
        spoof_img = apply_spoof(img, spoof_type)
        cv2.imwrite(os.path.join(spoof_dir, f"spoof_{spoof_type}_{i:02d}.jpg"), spoof_img)

    # Quality defect set
    defects = ["good", "blurry", "dark", "glare", "partial"]
    for defect in defects:
        for i in range(5):
            base, _ = synth_finger(person_id=100 + i, capture_seed=0)
            out = apply_defect(base, None if defect == "good" else defect)
            cv2.imwrite(os.path.join(quality_dir, f"{defect}_{i+1}.jpg"), out)

    return {
        "matching_dir": match_dir,
        "live_dir": live_dir,
        "spoof_dir": spoof_dir,
        "quality_dir": quality_dir,
        "n_people": n_people,
        "n_captures": n_captures,
    }


if __name__ == "__main__":
    info = make_dataset("synthetic_data", n_people=12, n_captures=3)
    print("Synthetic dataset written:", info)
