"""Fetch the pinned Bengali corpus. Keep the original chapter records."""
from pathlib import Path
import shutil
import hashlib
import csv
import urllib.request
import pyarrow.parquet as pq

revision = "b38ce1a508bd1ba3cd5b52b9dd1d7a376248e8ad"
url = f"https://huggingface.co/datasets/protibimbo/RabiChaya/resolve/{revision}/data/train-00000-of-00001.parquet"
path = Path("data/tagore.parquet")
path.parent.mkdir(exist_ok=True)
if not path.exists():
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=90) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out)
    pq.read_table(tmp, columns=["text"])
    tmp.replace(path)
if hashlib.sha256(path.read_bytes()).hexdigest() != "edbc5c8742db043bc760d77952c31a938b72fd8b45aaa1aa5b3ccf453984855e":
    raise ValueError("Unexpected checksum. Move data/tagore.parquet aside and retry.")
print(pq.ParquetFile(path).metadata)

# Optional direct links to reviewed, UTF-8 plain-text editions.
extra = path.parent / "extra"
extra.mkdir(exist_ok=True)
with open("sources.csv", encoding="utf8", newline="") as file:
    for row in csv.DictReader(file):
        name, link = row["filename"], row["url"]
        if Path(name).name != name or not name.endswith(".txt") or not link.startswith("https://"):
            raise ValueError(f"Expected a simple .txt filename and HTTPS URL for {name}")
        target = extra / name
        if target.exists():
            continue
        with urllib.request.urlopen(link, timeout=60) as response:
            text = response.read().decode("utf-8-sig").strip()
            if response.headers.get_content_type() == "text/html" or not text or text.startswith("<"):
                raise ValueError(f"Expected plain text from {link}")
        target.write_text(text, encoding="utf8")
        print("Saved", target)
