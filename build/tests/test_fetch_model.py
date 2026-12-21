"""Downloads one small file from the publisher, so it needs the network; run it apart from the unit tests."""
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "fetch_model.sh"
SMALL = "tokenizer/preprocessor_config.json"
SMALL_SHA = "3a159dfec9978a186a72ba085e0ad6a050f3968d8b364218d7bd13f5c89381f2"


def test_a_file_left_half_downloaded_is_fetched_again_instead_of_failing_the_checksum(tmp_path):
    model = tmp_path / "model"
    shutil.copytree(os.environ["TDECISION_MODEL_DIR"], model, ignore=shutil.ignore_patterns("__pycache__"))
    half = model / SMALL
    half.write_bytes(half.read_bytes()[:40])
    run = subprocess.run(["bash", str(SCRIPT), str(model)], env={**os.environ, "SKIP_GGUF": "1"},
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert hashlib.sha256(half.read_bytes()).hexdigest() == SMALL_SHA
