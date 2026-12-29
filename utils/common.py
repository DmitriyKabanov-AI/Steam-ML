"""Shared configuration and artifact paths."""
import os
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
CORE = ROOT / 'data/processed'
ART = ROOT / 'models/artifacts'
REPORT = ROOT / 'docs/reports'

def config() -> dict:
    with open(os.getenv('RADAR_CONFIG', ROOT / 'config/default.yaml')) as f:
        c = yaml.safe_load(f)
    c['mode'] = os.getenv('RADAR_MODE', c['mode'])
    for key in ('train_end','valid_end'):
        c[key] = os.getenv('RADAR_'+key.upper()) or c[key]
    c['review_snapshot'] = os.getenv('REVIEW_SNAPSHOT') or c['review_snapshot']
    coverage = os.getenv('COMPLETE_REVIEW_COVERAGE')
    if coverage is not None:
        if coverage.lower() not in ('true', 'false'):
            raise ValueError('COMPLETE_REVIEW_COVERAGE must be true or false')
        c['complete_review_coverage'] = coverage.lower() == 'true'
    return c

def client():
    import clickhouse_connect
    return clickhouse_connect.get_client(host=os.getenv('CH_HOST','localhost'), username=os.getenv('CH_USER','radar'), password=os.environ['CH_PASSWORD'])
