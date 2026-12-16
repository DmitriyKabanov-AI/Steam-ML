"""Fetch source files without substituting generated data."""
import json
import logging
import subprocess
from huggingface_hub import HfApi, hf_hub_download
from utils.common import RAW, config

def main():
    c = config()
    repo = 'FronkonGames/steam-games-dataset'
    api = HfApi()
    revision = c['hf_revision'] or api.dataset_info(repo, revision='refs/convert/parquet').sha
    paths = [p for p in api.list_repo_files(repo, repo_type='dataset', revision=revision) if p.endswith('.parquet')]
    if not paths:
        raise RuntimeError('No Parquet files found')
    for p in paths:
        hf_hub_download(repo, p, repo_type='dataset', revision=revision, local_dir=RAW/'games'/revision)
    reviews = RAW/'reviews'
    reviews.mkdir(parents=True, exist_ok=True)
    if not any(p.is_file() and (p.name.endswith(('.csv','.csv.gz','.parquet'))) for p in reviews.rglob('*')):
        subprocess.run(['kaggle','datasets','download','-d',c['review_dataset'],'-p',str(reviews),'--unzip'],check=True)
    (RAW/'manifest.json').write_text(json.dumps({'games_revision':revision,'games_files':paths,'review_dataset':c['review_dataset'],'review_snapshot':c['review_snapshot']},indent=2))
    logging.info('Downloaded source files')
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
