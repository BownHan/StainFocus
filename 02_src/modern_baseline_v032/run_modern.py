"""Run a fixed ConvNeXt comparison through the established baseline trainer."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '6'
os.environ['TORCH_CUDNN_V8_API_DISABLED'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import fcntl
import importlib.util
import json
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure():
    trainer = load_module('existing_baseline_trainer', ROOT / '02_src/deadline_baselines_v2/run_baselines.py')
    trainer.models = load_module('modern_classifier', SOURCE / 'models.py')
    trainer.P = json.loads((SOURCE / 'protocol.json').read_text())
    trainer.SOURCE = SOURCE
    trainer.RUN = ROOT / '05_runs/modern_baseline_v032'
    trainer.EXPORT = ROOT / '06_reports/export/modern_baseline_v032'
    original_release = trainer.release

    def release():
        # The trainer is reused verbatim and is part of the reproducibility receipt.
        original_release()
        dependency = ROOT / '02_src/deadline_baselines_v2/run_baselines.py'
        receipt = trainer.RUN / 'trainer_dependency.json'
        value = {'path': str(dependency), 'sha256': trainer.sha(dependency)}
        if receipt.exists():
            assert json.loads(receipt.read_text()) == value
        else:
            trainer.save(receipt, value)

    trainer.release = release
    return trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    trainer = configure()
    trainer.RUN.mkdir(parents=True, exist_ok=True)
    with (trainer.RUN / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            trainer.main(args.smoke)
        except Exception as error:
            trainer.save(trainer.RUN / 'FAILED.json', {
                'type': type(error).__name__, 'message': str(error),
                'traceback': traceback.format_exc(),
            })
            raise


if __name__ == '__main__':
    main()
