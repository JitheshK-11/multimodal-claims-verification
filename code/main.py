import os
import csv
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils import (
    load_env,
    call_gemini_vlm,
    build_vlm_prompt,
    process_claim_deterministically
)

def read_csv_to_dicts(file_path):
    """Reads a CSV file into a list of dictionaries."""
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)

def load_user_history(file_path):
    """Loads user history into a dictionary keyed by user_id."""
    history = {}
    if not os.path.exists(file_path):
        print(f"Warning: User history file not found at {file_path}")
        return history
    dicts = read_csv_to_dicts(file_path)
    for row in dicts:
        history[row["user_id"]] = row
    return history

def load_evidence_requirements(file_path):
    """Loads evidence requirements and builds a summary string."""
    reqs_text = ""
    if not os.path.exists(file_path):
        print(f"Warning: Evidence requirements file not found at {file_path}")
        return reqs_text
    dicts = read_csv_to_dicts(file_path)
    for row in dicts:
        reqs_text += f"- Rule {row['requirement_id']} ({row['claim_object']}): {row['minimum_image_evidence']} (Applies to: {row['applies_to']})\n"
    return reqs_text

def process_single_row(row, user_history_row, reqs_text, api_key, model_name):
    """Worker task to process a single row of the CSV."""
    claim_object = row["claim_object"]
    user_claim = row["user_claim"]
    
    # 1. Parse image paths
    image_paths_raw = row.get("image_paths", "").strip()
    if not image_paths_raw:
        image_paths = []
    else:
        # Relative image paths need to be resolved correctly from workspace root
        image_paths = [p.strip() for p in image_paths_raw.split(";") if p.strip()]
        
    # Check if images exist, otherwise they will be omitted by client
    valid_paths = []
    for path in image_paths:
        if not path.startswith("dataset/") and not path.startswith("dataset\\"):
            resolved_path = os.path.join(".", "dataset", path)
        else:
            resolved_path = os.path.join(".", path)
            
        if os.path.exists(resolved_path):
            valid_paths.append(resolved_path)
        else:
            print(f"Warning: Image file not found: {resolved_path}")

    # Get history summary
    history_summary = user_history_row.get("history_summary", "No history available.")
    
    # 2. Build VLM prompt
    prompt = build_vlm_prompt(claim_object, user_claim, history_summary, reqs_text)
    
    # 3. Call VLM (if images exist and key exists)
    vlm_result = None
    if valid_paths and api_key:
        try:
            vlm_result = call_gemini_vlm(api_key, prompt, valid_paths, model_name)
        except Exception as e:
            print(f"Error processing row for user {row['user_id']}: {e}")
            
    if not vlm_result:
        from utils import heuristic_vlm_fallback
        vlm_result = heuristic_vlm_fallback(row, user_history_row)
            
    # 4. Process deterministically in Python
    final_row = process_claim_deterministically(row, vlm_result, user_history_row, reqs_text)
    return final_row

def main():
    # 1. Setup environment
    load_env()
    
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Warning: GEMINI_API_KEY or GOOGLE_API_KEY not found in environment variables.")
        print("The pipeline will execute with fallback (deterministic mock) values.")
        
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    
    # Paths (relative to repository root)
    claims_path = os.environ.get("CLAIMS_CSV_PATH", "dataset/claims.csv")
    history_path = os.environ.get("USER_HISTORY_CSV_PATH", "dataset/user_history.csv")
    requirements_path = os.environ.get("EVIDENCE_REQUIREMENTS_CSV_PATH", "dataset/evidence_requirements.csv")
    output_path = os.environ.get("OUTPUT_CSV_PATH", "output.csv")
    
    print(f"Starting claim verification pipeline...")
    print(f"Loading files...")
    
    claims = read_csv_to_dicts(claims_path)
    user_history = load_user_history(history_path)
    requirements_text = load_evidence_requirements(requirements_path)
    
    if not claims:
        print("No claims to process. Exiting.")
        sys.exit(0)
        
    print(f"Loaded {len(claims)} claims to process.")
    
    results = []
    
    # Using ThreadPoolExecutor for concurrent requests
    max_workers = int(os.environ.get("MAX_WORKERS", "1"))
    print(f"Processing claims with {max_workers} concurrent workers using model: {model_name}...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_row = {}
        for index, row in enumerate(claims):
            user_id = row["user_id"]
            user_history_row = user_history.get(user_id, {
                "user_id": user_id,
                "history_flags": "none",
                "history_summary": "New user with no prior claim history."
            })
            future = executor.submit(
                process_single_row,
                row,
                user_history_row,
                requirements_text,
                api_key,
                model_name
            )
            future_to_row[future] = (index, row)
            
        # Collect results in order of completion, but we will sort them back to match original input order
        completed_rows = []
        for future in as_completed(future_to_row):
            index, original_row = future_to_row[future]
            try:
                processed_row = future.result()
                completed_rows.append((index, processed_row))
                print(f"[{len(completed_rows)}/{len(claims)}] Processed claim for user {original_row['user_id']} ({original_row['claim_object']})")
            except Exception as e:
                print(f"Error processing row index {index}: {e}")
                
        # Sort by original index to maintain order
        completed_rows.sort(key=lambda x: x[0])
        results = [row for index, row in completed_rows]

    # Write output CSV
    headers = [
        "user_id", "image_paths", "user_claim", "claim_object",
        "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
        "issue_type", "object_part", "claim_status", "claim_status_justification",
        "supporting_image_ids", "valid_image", "severity"
    ]
    
    print(f"Writing final outputs to {output_path}...")
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(results)
        
    print("Verification pipeline completed successfully!")

if __name__ == "__main__":
    main()
