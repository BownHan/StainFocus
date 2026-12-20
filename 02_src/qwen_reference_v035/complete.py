"""Complete the fixed protocol, recording invalid responses without resampling."""
import fcntl
import getpass
import json
import os
from pathlib import Path
import re

import inference as api

_parse = api.parse


def checked_answer(result, positive):
    try:
        return _parse(result, positive)
    except (ValueError, StopIteration, KeyError, TypeError, AttributeError):
        return {"unavailable":"invalid_answer"}


if __name__ == "__main__":
    os.umask(0o077)
    api.WORK.mkdir(exist_ok=True)
    endpoint = os.environ["DASHSCOPE_BASE_URL"].rstrip("/")
    assert re.fullmatch(r"https://[a-z0-9-]+\.cn-beijing\.maas\.aliyuncs\.com/compatible-mode/v1",endpoint)
    with (api.WORK/"inference.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        api.parse = checked_answer
        api.save(api.WORK/"completion_policy.json",dict(sha256=api.sha(Path(__file__).read_bytes()),
                 rule="First invalid response stops the case. Require two valid orders."))
        api.run(endpoint,os.getenv("DASHSCOPE_API_KEY") or getpass.getpass("API key: "))
