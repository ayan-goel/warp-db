"""Check remote stream framing and rank exit over in-memory FIFOs."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from queue import Queue
import secrets
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import relay


class Channels:
    def __init__(self):
        self.channels = defaultdict(Queue)

    def put(self, item, *, partition, timeout):
        self.channels[partition].put(item, timeout=timeout)

    def get(self, *, partition, timeout):
        return self.channels[partition].get(timeout=timeout)


def check(engine):
    env = {**os.environ, "WARPDB_SESSION_TOKEN": secrets.token_hex(32)}

    def launch(*args):
        return subprocess.Popen([sys.executable, "-m", "cluster", *args],
                                cwd=ROOT, env=env, stdout=subprocess.PIPE)

    def worker(endpoint, rank):
        with launch("worker", "--rank", str(rank), "--coordinator", endpoint, "--engine", engine) as child:
            if child.wait(timeout=60):
                raise RuntimeError("relay worker failed")

    def leader(endpoint):
        with launch("coordinator", "--listen", endpoint, "--inject-failure") as child:
            worker(endpoint, 0)
            output, _ = child.communicate(timeout=15)
            if child.returncode:
                raise RuntimeError("relay coordinator failed")
            return json.loads(output)

    channels = Channels()
    with ThreadPoolExecutor(max_workers=2) as pool:
        follower = pool.submit(relay.run, channels, 0, True, 1, lambda ep: worker(ep, 1))
        result = relay.run(channels, 0, True, 0, leader)
        follower.result()
    assert result["attempt"] == 2 and result["verified"] is True
    assert result["snapshot"] == result["failures"][0]["snapshot"]
    assert [row["turnover"] for row in result["rows"]] == [940, 540]
    assert len(channels.channels) == 4 and all(q.empty() for q in channels.channels.values())


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
