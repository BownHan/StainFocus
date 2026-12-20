import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'02_src/structural_followup_v5'));sys.path.insert(0,str(ROOT/'02_src/colpo_v2'));sys.path.insert(0,str(ROOT/'02_src/strong_core_v4'))
RUNS=ROOT/'05_runs/structural_followup_v7';CONFIG=ROOT/'03_configs/structural_followup_v7';LOGS=ROOT/'07_logs/structural_followup_v7';EXPORT=ROOT/'06_reports/export/structural_followup_v7'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def check_release():
 if (RUNS/'outer_evaluation_gate.json').exists():raise RuntimeError('Training closed after outer gate')
 release=json.loads((CONFIG/'training_release.json').read_text())
 if not release.get('approved') or not release.get('tests_passed') or not release.get('smoke_passed'):raise RuntimeError('Training release requirements missing')
 for name,digest in release['bound_files'].items():
  if sha(ROOT/name)!=digest:raise RuntimeError('Frozen source/config changed: '+name)
 return sha(CONFIG/'training_release.json')
