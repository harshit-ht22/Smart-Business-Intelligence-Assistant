"""Create or update a Hugging Face Spaces Docker deployment for the SmartBI backend.

Usage (after logging in once via `.venv/Scripts/hf.exe auth login`):
    .venv/Scripts/python.exe scripts/deploy_hf_space.py --space-name smartbi-backend
"""

import argparse
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi, get_token

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RUNTIME_DIRS = (
    "config",
    "database",
    "services",
    "rag",
    "models",
    "backend",
)


def _ignore_patterns(_directory: str, entries: list[str]) -> list[str]:
    """Exclude Python caches and test clutter when staging Space files."""
    ignored: list[str] = []
    for name in entries:
        if name in {"__pycache__", ".pytest_cache", ".DS_Store"} or name.endswith(".pyc"):
            ignored.append(name)
    return ignored


def stage_space_bundle(staging_dir: Path) -> None:
    """Assemble root-level Dockerfile, README.md, backend code, DB, ML models, and RAG index."""
    shutil.copy2(PROJECT_ROOT / "backend" / "Dockerfile", staging_dir / "Dockerfile")
    shutil.copy2(PROJECT_ROOT / "backend" / "README.md", staging_dir / "README.md")
    shutil.copy2(PROJECT_ROOT / "backend" / ".dockerignore", staging_dir / ".dockerignore")

    for rel_dir in RUNTIME_DIRS:
        src = PROJECT_ROOT / rel_dir
        if src.is_dir():
            shutil.copytree(src, staging_dir / rel_dir, ignore=_ignore_patterns, dirs_exist_ok=True)

    data_dest = staging_dir / "data"
    data_dest.mkdir(parents=True, exist_ok=True)
    db_src = PROJECT_ROOT / "data" / "business_intelligence.db"
    if not db_src.is_file():
        raise FileNotFoundError(f"Required SQLite database not found at {db_src}")
    shutil.copy2(db_src, data_dest / "business_intelligence.db")

    processed_src = PROJECT_ROOT / "data" / "processed"
    if processed_src.is_dir():
        shutil.copytree(
            processed_src,
            data_dest / "processed",
            ignore=_ignore_patterns,
            dirs_exist_ok=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy SmartBI backend to Hugging Face Spaces (CPU Basic free tier).")
    parser.add_argument("--space-name", default="smartbi-backend", help="Hugging Face Space name.")
    parser.add_argument("--private", action="store_true", help="Create as private Space (default: public).")
    args = parser.parse_args()

    token = get_token()
    if not token:
        print("ERROR: Not logged into Hugging Face. Run `.venv\\Scripts\\hf.exe auth login` first.")
        return 1

    api = HfApi(token=token)
    user_info = api.whoami()
    username = user_info["name"]
    repo_id = f"{username}/{args.space_name}"

    print(f"Authenticated as: {username}")
    print(f"Creating/updating Docker Space: {repo_id} (CPU Basic free tier)...")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(prefix="smartbi_hf_stage_") as tmp_dir:
        stage_dir = Path(tmp_dir)
        stage_space_bundle(stage_dir)
        print("Uploading backend, SQLite database, ML models, and ChromaDB index...")
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy SmartBI FastAPI Docker backend",
        )

    space_url = f"https://{username.lower().replace('_', '-')}-{args.space_name.lower()}.hf.space"
    print("\nSUCCESS! Hugging Face Space upload complete.")
    print(f"Space UI:   https://huggingface.co/spaces/{repo_id}")
    print(f"API Base:   {space_url}")
    print("\nNext steps:")
    print(f"1. Wait 2-4 minutes for Docker build on https://huggingface.co/spaces/{repo_id} to reach 'Running'.")
    print(f"2. (Optional) Add GEMINI_API_KEY in Space Settings -> Variables and secrets.")
    print(f"3. In Vercel Project Settings -> Environment Variables, set:")
    print(f"   NEXT_PUBLIC_API_BASE_URL = {space_url}")
    print("4. Trigger a Redeploy on Vercel so the frontend connects to your live backend.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
