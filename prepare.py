"""One work per document. Reserve 0 for unknown characters and 1 for end of work."""
from collections import defaultdict
from pathlib import Path
import json
import re
import unicodedata

import pyarrow.parquet as pq
import torch

data = Path("data")
chapters = defaultdict(list)
for row in pq.read_table(data / "tagore.parquet", columns=["work_id", "unit_index", "text"]).to_pylist():
    chapters[row["work_id"]].append((row["unit_index"], row["text"]))

extra = data / "extra"
extra.mkdir(exist_ok=True)
for path in sorted(extra.glob("*.txt")):
    chapters["extra/" + path.stem].append((0, path.read_text(encoding="utf-8-sig")))

def clean(text):
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()

docs = {}
seen = set()
for name, parts in chapters.items():
    text = clean("\n\n".join(t for _, t in sorted(parts)))
    if not text or text in seen:
        print("Skipping empty or duplicate work", name)
        continue
    seen.add(text)
    docs[name] = text

valid = {"chaturanga", "postmaster", "kabuliwala"}
if not valid <= docs.keys():
    raise ValueError("Missing validation works")
chars = sorted(set().union(*(set(t) for name, t in docs.items() if name not in valid)))
ids = {c: i for i, c in enumerate(chars, 2)}
streams = {"train": [], "valid": []}
manifest = {}
for name, text in docs.items():
    split = "valid" if name in valid else "train"
    streams[split].extend(ids.get(c, 0) for c in text)
    streams[split].append(1)
    manifest[name] = dict(split=split, characters=len(text))

(data / "works.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8")
print("Vocabulary including special tokens", len(chars) + 2)
for split, stream in streams.items():
    print(split, len(stream), "tokens,", stream.count(0), "unknown")
torch.save(dict(chars=chars, **{k: torch.tensor(v) for k, v in streams.items()}), data / "tokens.pt")
