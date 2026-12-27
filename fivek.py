"""Prepare paired research thumbnails. Review both FiveK licenses before downloading."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import random
import re
from urllib.request import urlopen
from urllib.parse import quote
from PIL import Image
from io import BytesIO

ROOT = "https://data.csail.mit.edu/graphics/fivek/"


def prepare(dest):
    dest.mkdir(exist_ok=True, parents=True)
    with urlopen(ROOT, timeout=90) as r:
        names = re.findall('src="img/thmb_c/(a[0-9]+[^"]+jpg)"', r.read().decode())
    if len(set(names)) != 5000:
        raise ValueError("Unexpected index")
    random.Random(121).shuffle(names)

    def download(i):
        for expert in "ac":
            path = dest / f"{i}{expert}.jpg"
            if path.exists():
                continue
            url = ROOT + f"img/thmb_{expert}/" + quote(names[i])
            with urlopen(url, timeout=60) as r:
                data = r.read()
            Image.open(BytesIO(data)).verify()
            path.write_bytes(data)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, range(1500)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    prepare(p.parse_args().folder)
