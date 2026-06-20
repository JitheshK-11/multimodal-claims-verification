# AI-Powered Multi-Modal Claims Verification System

An intelligent claims verification platform that combines **Gemini 2.5 Flash**, multimodal image analysis, and deterministic Python rule engines to automatically evaluate insurance and damage claims.

The system analyzes:

* Claim conversations
* Uploaded images
* User claim history
* Evidence requirements

to determine whether a claim is:

* Supported
* Contradicted
* Not Enough Information

while also detecting fraud indicators, prompt injection attempts, and evidence quality issues.

---

# Features

## Multi-Modal Claim Verification

Uses Gemini 2.5 Flash to:

* Analyze claim conversations
* Inspect uploaded images
* Identify damaged parts
* Detect issue types
* Estimate damage severity

## Deterministic Decision Engine

Business-critical decisions are handled through Python rules to ensure:

* Consistency
* Explainability
* Reproducibility
* Lower operational cost

## Risk Detection

Detects:

* Wrong object submissions
* Claim mismatches
* Prompt injection attempts
* Image manipulation indicators
* User history risks

## Evidence Validation

Evaluates whether submitted images meet the minimum evidence requirements before making a final decision.

## Caching & Rate Limit Handling

Includes:

* Local response caching
* Exponential backoff
* Gemini API quota protection
* Offline fallback mode

## Evaluation Framework

Measures:

* Claim Status Accuracy
* Object Part Accuracy
* Issue Type Accuracy
* Evidence Sufficiency Accuracy
* Risk Flag F1 Score
* Operational Cost and Latency

---

# System Architecture

```text
Claims CSV
     │
     ▼
Claim Extraction
     │
     ▼
Gemini Vision Analysis
     │
     ▼
Deterministic Rule Engine
     │
     ├── Evidence Validation
     ├── Risk Assessment
     ├── Severity Estimation
     └── Claim Decision
     │
     ▼
Output CSV
```

---

# Project Structure

```text
hackerrank-orchestrate-june26/
│
├── code/
│   ├── main.py
│   ├── utils.py
│   ├── README.md
│   └── evaluation/
│       ├── main.py
│       └── evaluation_report.md
│
├── dataset/
│   ├── claims.csv
│   ├── sample_claims.csv
│   ├── user_history.csv
│   ├── evidence_requirements.csv
│   └── images/
│
├── AGENTS.md
├── CLAUDE.md
├── README.md
└── .gitignore
```

---

# Technologies Used

* Python 3.10+
* Google Gemini 2.5 Flash
* Multimodal AI
* Rule-Based Reasoning
* CSV Processing
* SHA-256 Response Caching
* ThreadPoolExecutor
* Exponential Backoff Retry Logic

---

# Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/claimverify-ai.git
cd claimverify-ai
```

Create a `.env` file:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
MAX_WORKERS=1
```

---

# Running the Project

Run claim verification:

```bash
python code/main.py
```

Generate evaluation report:

```bash
python code/evaluation/main.py
```

---

# Output Schema

The system generates an `output.csv` file containing:

* user_id
* image_paths
* user_claim
* claim_object
* evidence_standard_met
* evidence_standard_met_reason
* risk_flags
* issue_type
* object_part
* claim_status
* claim_status_justification
* supporting_image_ids
* valid_image
* severity

---

# Security Measures

The platform includes protection against:

* Prompt Injection Attacks
* Image Instruction Overlays
* Non-Original Images
* Possible Image Manipulation
* Suspicious User History Patterns

High-risk claims are automatically flagged for manual review.

---

# Future Improvements

* Advanced fraud detection models
* Multi-image consistency validation
* Confidence-based manual review routing
* Enhanced visual grounding
* Production deployment APIs

---

# Author

Jithesh K

Artificial Intelligence & Machine Learning Engineering Student

Passionate about AI Agents, Machine Learning, Computer Vision, and Applied AI Systems.
