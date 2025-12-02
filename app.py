import streamlit as st
import cv2
import numpy as np
import pytesseract
import Levenshtein
import re

# Path to Tesseract – change only if your install path is different
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# ----------------- Helpers -----------------
def normalize(text: str) -> str:
    """Uppercase + keep only A–Z and 0–9."""
    return ''.join(ch for ch in text.upper() if ch.isalnum())


def center_crop(img_bgr: np.ndarray, crop_ratio: float = 0.85) -> np.ndarray:
    """Crop central region to reduce background."""
    h, w = img_bgr.shape[:2]
    ch, cw = int(h * crop_ratio), int(w * crop_ratio)
    y1 = (h - ch) // 2
    x1 = (w - cw) // 2
    y2 = y1 + ch
    x2 = x1 + cw
    return img_bgr[y1:y2, x1:x2]


def preprocess_images(img_bgr: np.ndarray):
    """
    Return:
      - gray_zoom: enlarged grayscale
      - thresh: thresholded B/W
      - cropped_bgr: cropped colour img used for OCR
    """
    cropped_bgr = center_crop(img_bgr, crop_ratio=0.80)

    gray = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2GRAY)
    gray_zoom = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    gray_blur = cv2.GaussianBlur(gray_zoom, (3, 3), 0)
    _, thresh = cv2.threshold(
        gray_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return gray_zoom, thresh, cropped_bgr


def extract_plate_like_text(raw_text: str) -> str:
    """
    Try to extract something that looks like an Indian number plate.
    Pattern: 2 letters + 2 digits + 1–2 letters + 3–4 digits.
    """
    text = raw_text.upper()
    text_clean = ''.join(ch for ch in text if ch.isalnum() or ch.isspace())
    text_one_line = text_clean.replace("\n", " ")

    pattern = r"[A-Z]{2}\s*[0-9]{2}\s*[A-Z]{1,2}\s*[0-9]{3,4}"
    match = re.search(pattern, text_one_line)
    if match:
        candidate = match.group(0)
        return normalize(candidate)

    return normalize(raw_text)


def run_ocr(gray_zoom: np.ndarray, thresh: np.ndarray) -> str:
    """Try multiple Tesseract configs and return raw text (no normalization)."""
    config_block = (
        r"--oem 3 --psm 6 "
        r"-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )
    config_single = (
        r"--oem 3 --psm 7 "
        r"-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )

    attempts = [
        ("thresh + block", thresh, config_block),
        ("gray   + block", gray_zoom, config_block),
        ("thresh + single", thresh, config_single),
        ("gray   + single", gray_zoom, config_single),
    ]

    for label, img, cfg in attempts:
        text = pytesseract.image_to_string(img, config=cfg)
        if text.strip():
            return text

    return ""  # no text detected


def plate_similarity_distance(user_norm: str, ocr_norm: str) -> int:
    """
    Custom distance:
    - Treat 0/O, 9/F, 5/S, 8/B, 1/I as similar.
    - If OCR is empty or very short compared to input -> return big distance.
    """
    # If OCR failed or way shorter, treat as bad match
    if not ocr_norm or len(ocr_norm) < 2:
        return 999

    if abs(len(user_norm) - len(ocr_norm)) > 3:
        return Levenshtein.distance(user_norm, ocr_norm)

    max_len = max(len(user_norm), len(ocr_norm))
    u = user_norm.ljust(max_len, "_")
    d = ocr_norm.ljust(max_len, "_")

    confusion_pairs = {
        ("0", "O"), ("O", "0"),
        ("1", "I"), ("I", "1"),
        ("5", "S"), ("S", "5"),
        ("8", "B"), ("B", "8"),
        ("9", "F"), ("F", "9"),
    }

    dist = 0
    for cu, cd in zip(u, d):
        if cu == cd:
            continue
        if (cu, cd) in confusion_pairs:
            continue  # ignore typical OCR confusion
        dist += 1

    return dist


# ----------------- Streamlit UI -----------------
st.title("🚗 Vehicle Number Plate Verification (OCR Prototype)")

st.write("**How to use:**")
st.write("1. Enter the vehicle number below.")
st.write("2. Upload a clear image of the number plate (or use your camera).")
st.write("3. Click **Check Vehicle Number** to see if they match.")

user_input = st.text_input(
    "Enter Vehicle Number (Example: KA09HB3396)",
    placeholder="KA09HB3396"
)

uploaded_image = st.file_uploader(
    "Upload plate / vehicle image",
    type=["jpg", "jpeg", "png"]
)
camera_image = st.camera_input("Or capture using your camera")

image_source = camera_image if camera_image is not None else uploaded_image

if st.button("Check Vehicle Number"):

    if not user_input:
        st.error("Please enter a vehicle number first.")
    elif image_source is None:
        st.error("Please upload an image or take a picture.")
    else:
        file_bytes = np.asarray(bytearray(image_source.read()), dtype=np.uint8)
        img_bgr_full = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img_bgr_full is None:
            st.error("Could not read image. Try another file.")
        else:
            # Show full image
            img_rgb_full = cv2.cvtColor(img_bgr_full, cv2.COLOR_BGR2RGB)
            st.image(
                img_rgb_full,
                caption="Full Captured / Uploaded Image",
                use_container_width=True
            )

            # Preprocess
            gray_zoom, thresh, cropped_bgr = preprocess_images(img_bgr_full)

            # Show cropped region
            cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
            st.image(
                cropped_rgb,
                caption="Cropped Plate Region (used for OCR)",
                use_container_width=True
            )

            # Show thresh
            st.image(
                thresh,
                caption="Preprocessed for OCR",
                use_container_width=True,
                clamp=True
            )

            # OCR
            raw_text = run_ocr(gray_zoom, thresh)

            if not raw_text.strip():
                st.error(
                    "OCR could not detect any text. "
                    "Try a closer, clearer image (high contrast, plate centered)."
                )
            else:
                # Extract plate-like candidate / normalize
                plate_candidate = extract_plate_like_text(raw_text)

                detected_raw = raw_text.strip()
                detected_norm = plate_candidate
                user_norm = normalize(user_input)

                st.markdown("### OCR Result")
                st.write("**Raw OCR Text:**")
                st.code(detected_raw)
                st.write(f"**Extracted Plate-Like Text (normalized):** `{detected_norm}`")
                st.write(f"**Normalized Input Text:** `{user_norm}`")

                # Plate-aware distance
                distance = plate_similarity_distance(user_norm, detected_norm)
                st.write(f"**Edit Distance (plate-aware):** `{distance}` (0 = exact/near-exact)")

                THRESHOLD = 2  # small tolerance
                if distance <= THRESHOLD:
                    st.success("✅ MATCH — Entered number matches the plate (allowing small OCR confusions).")
                else:
                    st.error("❌ MISMATCH — Entered number does not match the plate text.")
