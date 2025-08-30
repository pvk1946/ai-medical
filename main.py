"""
Streamlit app for prescription verification.
- OCR (pytesseract)
- Hugging Face NER pipeline (medical model)
- IBM Watson NLU for verification/metadata
"""

import os
import io
import re
from dotenv import load_dotenv
from PIL import Image
import numpy as np
import cv2
import pytesseract
import streamlit as st
from transformers import pipeline
from ibm_watson import NaturalLanguageUnderstandingV1
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from ibm_watson.natural_language_understanding_v1 import Features, EntitiesOptions, CategoriesOptions, RelationsOptions

# Load env
load_dotenv()
IBM_API_KEY = os.getenv("IBM_API_KEY")
IBM_URL = os.getenv("IBM_URL")
HF_MODEL = os.getenv("HUGGINGFACE_MODEL", "d4data/biomedical-ner-all")

st.set_page_config(page_title="Prescription Verifier", layout="wide")

# Initialize IBM Watson NLU client (lazy init)
def init_ibm_nlu():
    if not IBM_API_KEY or not IBM_URL:
        return None
    try:
        auth = IAMAuthenticator(IBM_API_KEY)
        nlu = NaturalLanguageUnderstandingV1(version="2024-08-01", authenticator=auth)
        nlu.set_service_url(IBM_URL)
        return nlu
    except Exception as e:
        st.error(f"Failed to init IBM NLU: {e}")
        return None

nlu_client = init_ibm_nlu()

# Load HF NER pipeline (cached by streamlit)
@st.cache_resource
def load_ner_model(model_name):
    try:
        ner_pipe = pipeline("ner", model=model_name, aggregation_strategy="simple")
        return ner_pipe
    except Exception as e:
        st.error(f"Failed to load NER model: {e}")
        return None

ner = load_ner_model(HF_MODEL)

# OCR preprocessing
def preprocess_image_for_ocr(pil_img: Image.Image) -> Image.Image:
    img = np.array(pil_img.convert("L"))
    h, w = img.shape
    if w < 1000:
        scale = 1000 / w
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    img = cv2.medianBlur(img, 3)
    img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 31, 15)
    return Image.fromarray(img)

def ocr_to_text(pil_img: Image.Image) -> str:
    processed = preprocess_image_for_ocr(pil_img)
    text = pytesseract.image_to_string(processed, lang='eng')
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)

# HF NER extraction
def extract_med_entities(text: str):
    if not ner:
        return []
    try:
        raw = ner(text)
        meds = []
        for ent in raw:
            group = ent.get("entity_group") or ent.get("entity")
            meds.append({
                "text": ent.get("word"),
                "type": group,
                "score": float(ent.get("score", 0.0)),
                "start": int(ent.get("start", 0)),
                "end": int(ent.get("end", 0))
            })
        return meds
    except Exception as e:
        st.warning(f"NER failed: {e}")
        return []

# IBM NLU analyze
def ibm_analyze(text: str):
    if not nlu_client:
        return {"error": "IBM NLU not configured."}
    try:
        resp = nlu_client.analyze(
            text=text,
            features=Features(
                entities=EntitiesOptions(sentiment=False, limit=50),
                categories=CategoriesOptions(limit=3),
                relations=RelationsOptions(limit=10)
            ),
            language="en"
        ).get_result()
        return resp
    except Exception as e:
        return {"error": str(e)}

# Dosage heuristics
DOSAGE_PATTERNS = [r"(\d+\s?mg)", r"(\d+\s?mcg)", r"(\d+\s?g)", r"(\d+/?\d+\s?ml)", r"(\d+\s?IU)"]
def find_dosages(text: str):
    found = []
    for pat in DOSAGE_PATTERNS:
        found += re.findall(pat, text, flags=re.IGNORECASE)
    # unique preserve order
    seen = set()
    out = []
    for d in found:
        d = d.strip()
        if d and d.lower() not in seen:
            out.append(d)
            seen.add(d.lower())
    return out

# Simple UI
st.title("AI Medical Prescription Verification (Streamlit)")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("Upload / Input")
    upload = st.file_uploader("Upload prescription image (jpg, png)", type=["jpg", "jpeg", "png"])
    st.markdown("OR paste text below if you already have extracted text:")
    manual_text = st.text_area("Prescription text (optional)", height=160)

with col2:
    st.header("Settings / Info")
    st.text("Hugging Face model:")
    st.write(HF_MODEL)
    if nlu_client:
        st.success("IBM NLU configured")
    else:
        st.warning("IBM NLU not configured. Results from IBM calls will not be available.")

run_button = st.button("Verify Prescription")

if run_button:
    # Acquire text either from manual input or OCR
    full_text = ""
    if manual_text and manual_text.strip():
        full_text = manual_text.strip()
    elif upload:
        try:
            image = Image.open(io.BytesIO(upload.read())).convert("RGB")
            st.image(image, caption="Uploaded", use_column_width=True)
            full_text = ocr_to_text(image)
        except Exception as e:
            st.error(f"Failed to read image: {e}")
            full_text = ""
    else:
        st.warning("Please upload an image or provide text.")
        full_text = ""

    if not full_text.strip():
        st.error("No text extracted. Try a clearer image or paste the text manually.")
    else:
        st.subheader("Extracted Text")
        st.code(full_text, language="text")

        with st.spinner("Running Hugging Face NER..."):
            entities = extract_med_entities(full_text)
        st.subheader("Hugging Face NER Entities")
        if entities:
            st.table(entities)
        else:
            st.info("No entities found or NER model not loaded.")

        with st.spinner("Running IBM Watson NLU analysis..."):
            ibm_result = ibm_analyze(full_text)
        st.subheader("IBM Watson NLU Result (summary)")
        if isinstance(ibm_result, dict) and ibm_result.get("error"):
            st.error(f"IBM NLU error: {ibm_result.get('error')}")
        else:
            # show top entities and categories
            ents = ibm_result.get("entities", []) if isinstance(ibm_result, dict) else []
            cats = ibm_result.get("categories", []) if isinstance(ibm_result, dict) else []
            st.write("Top IBM Entities:")
            if ents:
                # simplify fields
                simple = [{"text": e.get("text"), "type": e.get("type"), "confidence": e.get("confidence")} for e in ents]
                st.table(simple)
            else:
                st.write("No entities from IBM.")

            st.write("Top Categories:")
            if cats:
                st.table(cats)
            else:
                st.write("No categories from IBM.")

        # Dosage extraction
        dosages = find_dosages(full_text)
        st.subheader("Dosages Found")
        if dosages:
            st.write(", ".join(dosages))
        else:
            st.write("No dosages detected by heuristics.")

        # Simple verification rules
        st.subheader("Verification Summary & Warnings")
        warnings = []
        med_names = [e["text"] for e in entities if e.get("type", "").lower() in ("drug", "medication", "medicine", "drug_name", "drug")]
        if med_names and not dosages:
            warnings.append("Medications detected but no dosage found — manual verification recommended.")
        if isinstance(ibm_result, dict):
            low_conf = [e for e in ibm_result.get("entities", []) if e.get("confidence", 1.0) < 0.6]
            if low_conf:
                warnings.append(f"{len(low_conf)} IBM entities have low confidence (<0.6).")
        if not med_names:
            warnings.append("No medication names detected by the NER model — check input or use manual corrections.")
        if warnings:
            for w in warnings:
                st.warning(w)
        else:
            st.success("No immediate warnings detected; still review before clinical use.")

        # Show raw combined output (JSON-like)
        st.subheader("Combined Output (JSON-like)")
        combined = {
            "text": full_text,
            "huggingface_entities": entities,
            "ibm_nlu": ibm_result,
            "dosages": dosages,
            "warnings": warnings
        }
        st.json(combined)
