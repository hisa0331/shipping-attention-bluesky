"""Upload a built release folder to the Hugging Face Hub as a public dataset repository.

    hf auth login                     # once, with a write token
    python release/upload.py <release-folder> <user-or-org>/shipping-attention-bluesky
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("folder", type=Path)
ap.add_argument("repo_id")
a = ap.parse_args()
api = HfApi()
api.create_repo(a.repo_id, repo_type="dataset", private=False, exist_ok=True)
api.upload_folder(folder_path=a.folder, repo_id=a.repo_id, repo_type="dataset",
                  ignore_patterns=["__pycache__/*", ".DS_Store"], commit_message="Release identifiers, labels and interactions")
print(f"https://huggingface.co/datasets/{a.repo_id}")
