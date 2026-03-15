#!/usr/bin/env python3
"""
Batch pipeline runner.

Discovers every subdirectory inside root_dir and runs the full 3-stage
pipeline for each listing:

  Stage 1 – Ingest     → <out>/<listing>/ingestion_index.json
                          <out>/<listing>/ingestion_metadata.json
                          <out>/<listing>/ingestion_debug.txt
  Stage 2 – Preprocess → <out>/<listing>/preprocessed-data/
  Stage 3 – Targets    → <out>/<listing>/targets/

Usage:
    python pipeline.py --config config.yaml --out dataset-out/
    python pipeline.py --config config.yaml --out dataset-out/ --workers 4 --verbose
    python pipeline.py --config config.yaml --out dataset-out/ --skip-existing
    python pipeline.py --config config.yaml --out dataset-out/ --listing "My Listing"
"""

import argparse
import logging
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import yaml


# ─── Helpers ──────────────────────────────────────────────────────────────────

def setup_logging(verbose: bool, log_file: Optional[Path] = None) -> None:
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    root.handlers.clear()

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setLevel(logging.INFO)  # pipeline.log = high-level events only, even in verbose mode
        fh.setFormatter(fmt)
        root.addHandler(fh)

    # Silence noisy third-party libraries
    logging.getLogger("exifread").setLevel(logging.WARNING)


def load_base_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def write_temp_config(base: dict, overrides: dict) -> Path:
    """Merge overrides into a copy of base config and write to a temp file."""
    merged = {**base, **overrides}
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    )
    yaml.dump(merged, tmp)
    tmp.flush()
    return Path(tmp.name)


def run(cmd: list[str], label: str) -> bool:
    """Run a subprocess.

    - Output streams directly to the console (no double-timestamps, no noise in pipeline.log).
    - pipeline.log records only: start marker, done/fail line, and on failure the last 50 lines.
    """
    log = logging.getLogger("pipeline")
    log.info("▶  %s", label)
    start = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        stripped = line.rstrip()
        lines.append(stripped)
        if stripped:
            print(f"  {stripped}", flush=True)
    proc.wait()
    elapsed = time.monotonic() - start
    if proc.returncode == 0:
        log.info("✅ %s — %.1fs", label, elapsed)
        return True
    else:
        log.error("❌ %s — FAILED (exit=%d, %.1fs)", label, proc.returncode, elapsed)
        tail = lines[-50:] if len(lines) > 50 else lines
        if tail:
            log.error("   Last %d lines of output:", len(tail))
            for l in tail:
                log.error("   │ %s", l)
        return False


def is_listing_complete(listing_out: Path) -> bool:
    """Return True only when all three stages have written their outputs."""
    return all([
        (listing_out / "ingestion_index.json").exists(),
        (listing_out / "ingestion_metadata.json").exists(),
        (listing_out / "preprocessed-data" / "manifest.json").exists(),
        (listing_out / "targets" / "manifest.json").exists(),
    ])


# ─── Per-listing pipeline ─────────────────────────────────────────────────────

def run_listing(
    listing_name: str,
    base_config: dict,
    config_path: Path,
    out_root: Path,
    workers: int,
    verbose: bool,
    skip_existing: bool,
    python: str,
) -> bool:
    """Run all three stages for a single listing. Returns True if all succeeded."""
    log = logging.getLogger("pipeline")
    listing_out = out_root / listing_name
    listing_out.mkdir(parents=True, exist_ok=True)

    index_path    = listing_out / "ingestion_index.json"
    metadata_path = listing_out / "ingestion_metadata.json"
    debug_path    = listing_out / "ingestion_debug.txt"
    preprocess_out = listing_out / "preprocessed-data"
    targets_out    = listing_out / "targets"

    # ── Stage 1: Ingest ───────────────────────────────────────────────────────
    log.info("── Stage 1: Ingest ──────────────────────────────────────────")
    if skip_existing and index_path.exists() and metadata_path.exists():
        log.info("  Skipping (outputs already exist)")
    else:
        ingest_overrides = {
            "listing_folder_name": listing_name,
            "index_path":    str(index_path),
            "metadata_path": str(metadata_path),
            "debug_path":    str(debug_path),
        }
        tmp_cfg = write_temp_config(base_config, ingest_overrides)
        try:
            cmd = [python, "ingest.py", "--config", str(tmp_cfg)]
            if verbose:
                cmd.append("--verbose")
            ok = run(cmd, f"{listing_name}/ingest")
        finally:
            tmp_cfg.unlink(missing_ok=True)
        if not ok:
            return False

    # ── Stage 2: Preprocess ───────────────────────────────────────────────────
    log.info("── Stage 2: Preprocess ──────────────────────────────────────")
    preprocess_manifest = preprocess_out / "manifest.json"
    if skip_existing and preprocess_manifest.exists():
        log.info("  Skipping (outputs already exist)")
    else:
        cmd = [
            python, "-m", "preprocess.cli",
            "--input",  str(metadata_path),
            "--out",    str(preprocess_out),
            "--config", str(config_path),
        ]
        if workers > 0:
            cmd += ["--workers", str(workers)]
        if verbose:
            cmd.append("--verbose")
        ok = run(cmd, f"{listing_name}/preprocess")
        if not ok:
            return False

    # ── Stage 3: Targets ─────────────────────────────────────────────────────
    log.info("── Stage 3: Targets ─────────────────────────────────────────")
    targets_manifest = targets_out / "manifest.json"
    if skip_existing and targets_manifest.exists():
        log.info("  Skipping (outputs already exist)")
    else:
        targets_overrides = {
            "listing_folder_name": listing_name,
        }
        tmp_cfg = write_temp_config(base_config, targets_overrides)
        try:
            cmd = [
                python, "-m", "targets.cli",
                "--input",        str(index_path),
                "--out",          str(targets_out),
                "--config",       str(tmp_cfg),
                "--workers",      str(workers if workers > 0 else 1),
                "--preprocess-out", str(preprocess_out),
            ]
            if verbose:
                cmd.append("--verbose")
            ok = run(cmd, f"{listing_name}/targets")
        finally:
            tmp_cfg.unlink(missing_ok=True)
        if not ok:
            return False

    return True


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the full ingest → preprocess → targets pipeline for every listing in root_dir.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config",  type=Path, required=True,
                        help="Path to base config.yaml")
    parser.add_argument("--out",     type=Path, required=True,
                        help="Root output directory (one sub-dir per listing)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Workers for preprocess/targets stages (default: 1)")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose logging in all stages")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip a stage if its output already exists")
    parser.add_argument("--listing", type=str, default=None,
                        help="Process only this one listing name (for testing)")
    # Default to .venv in the project root if it exists and we're not already inside it
    _script_dir = Path(__file__).parent
    _venv_python = _script_dir / ".venv" / "bin" / "python"
    _default_python = str(_venv_python) if _venv_python.exists() else sys.executable
    parser.add_argument("--python", type=str, default=_default_python,
                        help="Python executable to use (default: .venv/bin/python if present, else current interpreter)")
    args = parser.parse_args()

    log_file = args.out / "pipeline.log"
    setup_logging(args.verbose, log_file)
    log = logging.getLogger("pipeline")

    # Load base config
    if not args.config.exists():
        log.error("Config not found: %s", args.config)
        return 1
    base_config = load_base_config(args.config)

    root_dir = Path(base_config.get("root_dir", "")).expanduser().resolve()
    if not root_dir.exists():
        log.error("root_dir does not exist: %s", root_dir)
        return 1

    # Discover listings
    if args.listing:
        listings = [args.listing]
        log.info("Single-listing mode: %s", args.listing)
    else:
        listings = sorted(
            d.name for d in root_dir.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )
        log.info("Discovered %d listing(s) in %s", len(listings), root_dir)

    if not listings:
        log.error("No listing directories found in %s", root_dir)
        return 1

    out_existed = args.out.exists()
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.skip_existing and out_existed:
        args.skip_existing = True
        log.info("Output directory already exists — resuming mode enabled (completed stages will be skipped)")

    # Summary tracking
    results: dict[str, bool] = {}
    total_start = time.monotonic()

    for i, listing in enumerate(listings, 1):
        listing_dir = root_dir / listing
        if not listing_dir.is_dir():
            log.warning("[%d/%d] Skipping '%s' (not a directory)", i, len(listings), listing)
            results[listing] = False
            continue

        log.info("")
        log.info("━" * 60)
        log.info("[%d/%d]  %s", i, len(listings), listing)
        log.info("━" * 60)

        if args.skip_existing and is_listing_complete(args.out / listing):
            log.info("  ✅ Already complete — skipping")
            results[listing] = True
            continue

        listing_start = time.monotonic()
        ok = run_listing(
            listing_name=listing,
            base_config=base_config,
            config_path=args.config,
            out_root=args.out,
            workers=args.workers,
            verbose=args.verbose,
            skip_existing=args.skip_existing,
            python=args.python,
        )
        elapsed = time.monotonic() - listing_start
        results[listing] = ok
        status = "✅ OK" if ok else "❌ FAILED"
        log.info("%s  %s  (%.1fs)", status, listing, elapsed)

    # Final summary
    total_elapsed = time.monotonic() - total_start
    passed = sum(v for v in results.values())
    failed = len(results) - passed

    log.info("")
    log.info("━" * 60)
    log.info("PIPELINE SUMMARY  –  %.1fs total", total_elapsed)
    log.info("━" * 60)
    log.info("  ✅ Passed : %d", passed)
    log.info("  ❌ Failed : %d", failed)
    if failed:
        log.info("")
        log.info("  Failed listings:")
        for name, ok in results.items():
            if not ok:
                log.info("    • %s", name)
    log.info("")
    log.info("Logs saved to: %s", log_file)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
