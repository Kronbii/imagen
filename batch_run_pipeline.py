import os
import subprocess
import yaml

CONFIG_PATH = "config.yaml"
DATA_DIR = "data"

OUTPUTS_ROOT = "outputs"

def get_output_paths(listing_folder):
    base = os.path.join(OUTPUTS_ROOT, listing_folder)
    ingest_out = os.path.join(base, "ingestion-output")
    preproc_out = os.path.join(base, "preprocessed-data")
    target_out = os.path.join(base, "target-data")
    return ingest_out, preproc_out, target_out

def get_listing_folders():
    return [
        f for f in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, f)) and not f.endswith(".zip")
    ]

def update_config(listing_folder, ingest_out, preproc_out, target_out):
    with open(CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f)
    config['listing_folder_name'] = listing_folder
    config['ingestion_output'] = ingest_out
    config['preprocessed_output'] = preproc_out
    config['target_output'] = target_out
    # Set per-listing output paths for ingestion outputs
    config['index_path'] = os.path.join(ingest_out, 'ingestion_index.json')
    config['metadata_path'] = os.path.join(ingest_out, 'ingestion_metadata.json')
    config['debug_path'] = os.path.join(ingest_out, 'ingestion_debug.txt')
    with open(CONFIG_PATH, 'w') as f:
        yaml.dump(config, f)

def run_pipeline():
    folders = get_listing_folders()
    os.makedirs(OUTPUTS_ROOT, exist_ok=True)
    for folder in folders:
        ingest_out, preproc_out, target_out = get_output_paths(folder)
        targets_log = os.path.join(target_out, "targets.log")
        if os.path.exists(targets_log):
            print(f"Skipping {folder}: already completed (targets.log exists).")
            continue
        print(f"\n=== Processing: {folder} ===")
        # Ensure output directories exist
        os.makedirs(ingest_out, exist_ok=True)
        os.makedirs(preproc_out, exist_ok=True)
        os.makedirs(target_out, exist_ok=True)
        update_config(folder, ingest_out, preproc_out, target_out)
        try:
            # Stage 1: Ingestion
            subprocess.run([
                "python", "ingest.py", "--config", CONFIG_PATH
            ], check=True)
            # Stage 2: RAW Preprocessing
            subprocess.run([
                "python", "-m", "preprocess.cli",
                "--input", os.path.join(ingest_out, "ingestion_metadata.json"),
                "--out", preproc_out,
                "--config", CONFIG_PATH,
                "--verbose"
            ], check=True)
            # Stage 3: Target Preprocessing
            subprocess.run([
                "python", "-m", "targets.cli",
                "--input", os.path.join(ingest_out, "ingestion_index.json"),
                "--out", target_out,
                "--config", CONFIG_PATH,
                "--verbose"
            ], check=True)
            # Stage 4: Validation
            subprocess.run([
                "python", "validate_pipeline.py",
                "--index", os.path.join(ingest_out, "ingestion_index.json"),
                "--inputs", preproc_out,
                "--targets", target_out,
                "--samples", "3"
            ], check=True)
            print(f"=== Done: {folder} ===\n")
        except subprocess.CalledProcessError as e:
            print(f"ERROR: Pipeline failed for {folder}. Skipping.\n{e}")
            continue

if __name__ == "__main__":
    run_pipeline()
