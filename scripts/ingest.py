"""Fetch real source files and expose download progress to the notebook."""
import json
import logging
import os
import subprocess

# Set before importing the Hub library: its progress configuration is read at import.
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '0'
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import enable_progress_bars
from utils.common import RAW, config


def size_text(size):
    return 'unknown' if size is None else f'{size / 1024**2:,.2f} MiB'


def main():
    c = config()
    repo = 'FronkonGames/steam-games-dataset'
    enable_progress_bars()
    print('PHASE: Hugging Face — requesting source revision and file list', flush=True)
    api = HfApi()
    revision = c['hf_revision'] or api.dataset_info(repo, revision='refs/convert/parquet').sha
    paths = [p for p in api.list_repo_files(repo, repo_type='dataset', revision=revision) if p.endswith('.parquet')]
    if not paths:
        raise RuntimeError('No Parquet files found')
    # Metadata is informational; a failure here must not block the original download.
    sizes = {}
    try:
        for entry in api.get_paths_info(repo, paths=paths, repo_type='dataset', revision=revision):
            if getattr(entry, 'size', None) is not None:
                sizes[entry.path] = entry.size
    except Exception as exc:
        logging.warning('File size metadata unavailable: %s', type(exc).__name__)
    total = sum(sizes.values()) if len(sizes) == len(paths) else None
    print(f'Hugging Face: {len(paths)} files; total expected: {size_text(total)}', flush=True)
    completed = 0
    for i, p in enumerate(paths, 1):
        print(f'PHASE: Hugging Face — file {i}/{len(paths)}: {p} ({size_text(sizes.get(p))})', flush=True)
        downloaded = hf_hub_download(repo, p, repo_type='dataset', revision=revision, local_dir=RAW/'games'/revision)
        from pathlib import Path
        completed += Path(downloaded).stat().st_size
        print(f'Hugging Face: {i}/{len(paths)} complete (downloaded or cached); '
              f'{size_text(completed)} / {size_text(total)}', flush=True)
    reviews = RAW/'reviews'
    reviews.mkdir(parents=True, exist_ok=True)
    if not any(p.is_file() and p.name.endswith(('.csv','.csv.gz','.parquet')) for p in reviews.rglob('*')):
        print(f'PHASE: Kaggle — requesting/downloading archive: {c["review_dataset"]}', flush=True)
        print('Kaggle: native transfer progress when available; archive extraction follows download.', flush=True)
        env = os.environ.copy()
        env.pop('TQDM_DISABLE', None)
        env.update(PYTHONUNBUFFERED='1', TQDM_MININTERVAL='1')
        # No --quiet: retain native byte counters, rate and ETA. Keep the existing download/extraction behavior.
        subprocess.run(['kaggle','datasets','download','-d',c['review_dataset'],'-p',str(reviews),'--unzip'],check=True,env=env)
    else:
        print('PHASE: Kaggle — existing review files found; skipping download', flush=True)
    files = [p for p in reviews.rglob('*') if p.is_file() and p.name.endswith(('.csv','.csv.gz','.parquet'))]
    print(f'Kaggle: {len(files)} local review files; {size_text(sum(p.stat().st_size for p in files))}', flush=True)
    print('PHASE: Writing source manifest', flush=True)
    (RAW/'manifest.json').write_text(json.dumps({'games_revision':revision,'games_files':paths,'review_dataset':c['review_dataset'],'review_snapshot':c['review_snapshot']},indent=2))
    logging.info('Downloaded source files')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
