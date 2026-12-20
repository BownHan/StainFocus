"""Independent v2 paths, deterministic random state and immutable cohort contracts."""
import hashlib
import json
import random
import resource
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / '05_runs/external_v2'
CONFIG = ROOT / '03_configs/external_v2/protocol.json'
SPLIT_SHA = '7d6d55a1d0eebc4559b8cfddd03b30c3c79cdd765156e4ec02e5078ad52cb733'


def setup(seed):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(6)
    torch.hub.set_dir(str(ROOT / '01_data/pretrained_cache/hub'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix=path.name + '.', suffix='.tmp', delete=False) as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2))
        tmp = Path(handle.name)
    tmp.replace(path)


def data():
    path = ROOT / '01_data/manifests/cases.csv'
    # The published cohort is locked by default. Local replications pin their own manifest.
    override = path.with_name("local_cases.sha256")
    expected = override.read_text().strip() if override.exists() else SPLIT_SHA
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected case manifest. See README for the split contract.")
    cases = pd.read_csv(path)
    images = pd.read_csv(ROOT / '01_data/manifests/images.csv').merge(cases[['case_id', 'fold']], on='case_id', validate='many_to_one')
    assert (len(cases), cases.identity_key.nunique(), len(images)) == (580, 524, 1044)
    assert cases.groupby('identity_key').fold.nunique().max() == 1
    return images, cases


def partition(cases, outer):
    parts = [cases[~cases.fold.isin([outer, (outer + 1) % 5])], cases[cases.fold == (outer + 1) % 5], cases[cases.fold == outer]]
    groups = [set(p.identity_key) for p in parts]
    assert all(not groups[a] & groups[b] for a in range(3) for b in range(a + 1, 3))
    return parts


def close_loaders(loaders):
    for loader in loaders:
        iterator = getattr(loader, '_iterator', None)
        if iterator is not None:
            iterator._shutdown_workers()
