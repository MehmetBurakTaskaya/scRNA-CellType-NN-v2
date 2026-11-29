"""Fetch the three datasets.

    python scripts/01_download_data.py --group hao        GEO GSE164378, 10x 3' CITE-seq (about 1.23 GB)
    python scripts/01_download_data.py --group pbmcbench  Zenodo 10.5281/zenodo.3357167, one member (56 MB)
    python scripts/01_download_data.py --group pancreas   same archive, the combined human pancreas table (64 MB)

Hao et al. (2021): only the 3' RNA and ADT matrices of the per-sample GEO files and the series' 3' cell
metadata are fetched; the 5' data are not used. From the Zenodo archive (which answers HTTP range
requests) only the needed members are transferred. Sizes and sha256 go to results/download_manifest.json.
"""

import argparse
import datetime
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
RESULTS = os.path.join(ROOT, "results")
MANIFEST = os.path.join(RESULTS, "download_manifest.json")

GEO = "https://ftp.ncbi.nlm.nih.gov/geo"
HAO_FILES = [
    ("samples/GSM5008nnn/GSM5008737/suppl/GSM5008737_RNA_3P-barcodes.tsv.gz", "hao"),
    ("samples/GSM5008nnn/GSM5008737/suppl/GSM5008737_RNA_3P-features.tsv.gz", "hao"),
    ("samples/GSM5008nnn/GSM5008737/suppl/GSM5008737_RNA_3P-matrix.mtx.gz", "hao"),
    ("samples/GSM5008nnn/GSM5008738/suppl/GSM5008738_ADT_3P-barcodes.tsv.gz", "hao"),
    ("samples/GSM5008nnn/GSM5008738/suppl/GSM5008738_ADT_3P-features.tsv.gz", "hao"),
    ("samples/GSM5008nnn/GSM5008738/suppl/GSM5008738_ADT_3P-matrix.mtx.gz", "hao"),
    ("series/GSE164nnn/GSE164378/suppl/GSE164378_sc.meta.data_3P.csv.gz", "hao"),
]
ZENODO = "https://zenodo.org/records/3357167/files/scRNAseq_Benchmark_datasets.zip?download=1"
ZIP_SIZE = 3671466589
ZENODO_MEMBERS = {
    "pbmcbench": ["Inter-dataset/PbmcBench/Prior-knowledge-classifiers data/Marker_Genes_Classifiers_data.csv",
                  "Inter-dataset/PbmcBench/Prior-knowledge-classifiers data/Marker_Genes_Classifiers_Labels.csv"],
    "pancreas": ["Inter-dataset/Pancreatic/Combined_HumanPancreas_data.csv",
                 "Inter-dataset/Pancreatic/Labels.csv",
                 "Inter-dataset/Pancreatic/ReadME.txt",
                 "Inter-dataset/Pancreatic/Statistics.xlsx"],
}


def load_manifest():
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_manifest(m):
    os.makedirs(RESULTS, exist_ok=True)
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump(m, f, indent=1, sort_keys=True)


def fetch_http(path, group, manifest):
    url = "%s/%s" % (GEO, path)
    target = os.path.join(RAW, group, os.path.basename(path))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    part = target + ".part"
    t0 = time.time()
    for attempt in range(6):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:
                    f.truncate(0)
                while True:
                    chunk = r.read(8 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            break
        except (IOError, OSError) as e:
            print("  retry %d (%s)" % (attempt + 1, e), flush=True)
            time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit("could not fetch %s" % url)
    h = hashlib.sha256()
    with open(part, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    os.replace(part, target)
    manifest["%s/%s" % (group, os.path.basename(path))] = {
        "bytes": os.path.getsize(target), "sha256": h.hexdigest(), "source": url,
        "fetched": datetime.date.today().isoformat()}
    print("  %-60s %8.1f MB  %5.0f s" % (os.path.basename(path), os.path.getsize(target) / 1e6, time.time() - t0),
          flush=True)


class RangeFile(io.RawIOBase):
    """A read-only, seekable view of the remote archive, fetched in blocks with HTTP Range."""

    def __init__(self, url, size):
        self.url, self.size, self.pos, self.block = url, size, 0, 1 << 20
        self.buf_start, self.buf = 0, b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = offset if whence == io.SEEK_SET else (self.pos + offset if whence == io.SEEK_CUR else self.size + offset)
        return self.pos

    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (start, end)})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) == end - start + 1:
                    return data
                raise IOError("short read")
            except (IOError, OSError) as e:
                print("  retry %d (%s)" % (attempt + 1, e), flush=True)
                time.sleep(5 * (attempt + 1))
        raise SystemExit("range request failed")

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.buf_start <= self.pos and self.pos + n <= self.buf_start + len(self.buf)):
            self.buf_start = self.pos
            self.buf = self._fetch(self.pos, min(self.size, self.pos + max(n, self.block)) - 1)
        i = self.pos - self.buf_start
        out = self.buf[i:i + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def fetch_zenodo(group, manifest):
    rf = RangeFile(ZENODO, ZIP_SIZE)
    zf = zipfile.ZipFile(rf)
    for name in ZENODO_MEMBERS[group]:
        info = zf.getinfo(name)
        rf.block = max(1 << 16, min(8 << 20, info.compress_size + (1 << 16)))
        target = os.path.join(RAW, group, os.path.basename(name))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        t0, h = time.time(), hashlib.sha256()
        with zf.open(info) as src, open(target + ".part", "wb") as dst:   # zipfile checks CRC-32
            for chunk in iter(lambda: src.read(4 << 20), b""):
                h.update(chunk)
                dst.write(chunk)
        os.replace(target + ".part", target)
        manifest["%s/%s" % (group, os.path.basename(name))] = {
            "bytes": info.file_size, "sha256": h.hexdigest(), "source": ZENODO + " :: " + name,
            "fetched": datetime.date.today().isoformat()}
        print("  %-60s %8.1f MB  %5.0f s" % (os.path.basename(name), info.file_size / 1e6, time.time() - t0),
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["hao", "pbmcbench", "pancreas"], required=True)
    a = ap.parse_args()
    manifest = load_manifest()
    if a.group == "hao":
        for path, group in HAO_FILES:
            fetch_http(path, group, manifest)
            save_manifest(manifest)
    else:
        fetch_zenodo(a.group, manifest)
        save_manifest(manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
