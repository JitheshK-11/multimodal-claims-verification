# HackerRank Orchestrate — Claim Verification System (Python Implementation)

This is the core Python implementation for the claim verification system, combining a multi-modal Visual Language Model (VLM) for visual extraction and a deterministic Python rule-engine for verification logic.

---

## 1. Directory Structure

```text
code/
├── main.py                       # Production terminal entry point
├── utils.py                      # Shared API clients, base64 encoders, and business rules
├── README.md                     # You are here
└── evaluation/
    ├── main.py                   # Offline and online evaluation harness
    └── evaluation_report.md      # Auto-generated operational and accuracy evaluation report
```

---

## 2. Requirements & Setup

### Environment Variables
The system is built to load API configurations from environment variables or a `.env` file in the root workspace. Create a `.env` file with the following variables:

```bash
# Set your Gemini API key (Primary model)
GEMINI_API_KEY=your_gemini_api_key_here

# Alternatively, set Google API Key
GOOGLE_API_KEY=your_google_api_key_here

# Model name configuration (defaults to gemini-2.5-flash)
GEMINI_MODEL=gemini-2.5-flash

# Maximum parallel thread pool size (defaults to 5)
MAX_WORKERS=5
```

### Dependencies
This codebase has **zero external package dependencies**! All API calls are executed using Python's standard `urllib.request` library. It runs out-of-the-box on standard Python 3.10+ environments without requiring `pip install`.

---

## 3. How to Run

### Run Production Pipeline
To run the production pipeline on `dataset/claims.csv` and generate `output.csv`:
```bash
python code/main.py
```

### Run Evaluation Suite
To evaluate the system's accuracy and generate the comparison report:
```bash
python code/evaluation/main.py
```
*Note: If no API key is present, the evaluation script will run in **Offline Mock Mode**, utilizing simulated VLM responses matching ground truth data to verify the piping and metrics calculation.*

---

## 4. Verification Logic & Design

1. **Extraction (VLM)**: The VLM reads the chat transcript and extracts the claimed object part, claimed damage type, and visual observations from the images (visible part, visible issue type, and severity).
2. **Confidence Scoring**: The VLM estimates a confidence score (from 0.0 to 1.0) based on image clarity, which is appended to the final justification text.
3. **Decoupled Verification (Deterministic Python)**:
   * **Evidence Sufficiency**: Evaluated independently of the claim decision. Set to `false` if wrong objects are shown, the incorrect angle is used, or the image is too cropped/obstructed to inspect the claimed area.
   * **Claim Status**: Set to `supported` if the visible part and issue match the claim. Set to `contradicted` if there is a claim mismatch, if wrong objects are shown, or if the part is visible but no damage is present (`damage_not_visible`). Set to `not_enough_information` if the evidence sufficiency standard is not met.
   * **Risk Flag Consolidation**: Merges visual anomalies with historical flags from `dataset/user_history.csv`. Severe flags (e.g. `non_original_image`, `claim_mismatch`, `wrong_object`, `user_history_risk`) automatically escalate the row to trigger `manual_review_required`.
