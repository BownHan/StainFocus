"""Isolated paths and a hash-bound release; no legacy RUNS writes."""
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'02_src/strong_core_v4'
sys.path.insert(0,str(ROOT/'02_src/colpo_v2'))
CONFIG=ROOT/'03_configs/strong_core_v4'
RUNS=ROOT/'05_runs/strong_core_v4'
LOGS=ROOT/'07_logs/strong_core_v4'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_release(*,release_path=None,runs=None):
    r=RUNS if runs is None else Path(runs)
    if (r/'outer_evaluation_gate.json').exists():raise RuntimeError('Training forbidden after outer gate')
    path=CONFIG/'training_release.json' if release_path is None else Path(release_path)
    release=json.loads(path.read_text())
    if release.get('stage')!='released':raise RuntimeError('Training release is not complete')
    for name,expected in release['bound_files'].items():
        if sha(ROOT/name)!=expected:raise RuntimeError('Bound source/config/check changed: '+name)
    if not release.get('parent_design_approved') or not release.get('synthetic_contracts_passed') or not release.get('train_only_smoke_passed'):
        raise RuntimeError('Required pretraining review/tests/smoke missing')
    return sha(path)
