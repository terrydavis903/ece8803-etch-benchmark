"""Upload app/, etchbench/ and results/ to a Hugging Face Space, keeping the repo layout.

app/README.md, app/requirements.txt and app/packages.txt are also uploaded to the Space root, where Hugging Face
reads the Space card, pip dependencies and apt packages. Log in first with `hf auth login`.
"""
import argparse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

REPO = Path(__file__).resolve().parents[1]
FOLDERS = ("app", "etchbench", "results")
EXCLUDED_DIRS = {"__pycache__"}


def space_files() -> list[tuple[Path, str]]:
    """(local file, path in the Space) for every file to upload."""
    files = []
    for folder in FOLDERS:
        for p in sorted((REPO / folder).rglob("*")):
            rel = p.relative_to(REPO)
            if p.is_file() and not EXCLUDED_DIRS & set(rel.parts) and p.suffix not in {".pyc", ".tmp"}:
                files.append((p, rel.as_posix()))
    files += [(REPO / "app" / name, name) for name in ("README.md", "requirements.txt", "packages.txt")]
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space", required=True, help="OWNER/NAME of the Hugging Face Space")
    parser.add_argument("--dry-run", action="store_true", help="list the files and total size, upload nothing")
    args = parser.parse_args()

    files = space_files()
    total = sum(p.stat().st_size for p, _ in files)
    for p, dest in files:
        print(f"{p.stat().st_size:>10,}  {dest}")
    print(f"{len(files)} files, {total / 1e6:.2f} MB -> {args.space}")
    if args.dry_run:
        return

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.create_commit(args.space, repo_type="space", commit_message="Deploy etch benchmark demo",
                      operations=[CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(p)) for p, dest in files])
    print(f"Uploaded: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
