"""Build the gene sets Polariseq ships, in python/polariseq/data/gene_sets/.

    python scripts/build_gene_sets.py HUMAN_GMT MOUSE_GMT

Inputs: the MSigDB Hallmark collections, release 2025.1, 50 sets each (CC BY 4.0;
attribution in THIRD_PARTY_NOTICES.md and in NOTICE.txt beside the outputs):

- h.all.v2025.1.Hs.symbols.gmt,
  https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2025.1.Hs/
- mh.all.v2025.1.Mm.symbols.gmt,
  https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2025.1.Mm/

Outputs: hallmark_human.gmt.gz and hallmark_mouse.gmt.gz, the same sets and genes
in the same order, with the description field (a web address) left empty.
"""

from __future__ import annotations

import gzip
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "python" / "polariseq" / "data" / "gene_sets"

# The release files these outputs are built from.
SHA256 = {
    "hallmark_human": "f22066af72e215ccb7b89d88e492c07e1eef17534c2ca7b0f9902cfecbbdd8e9",
    "hallmark_mouse": "2909a73db35f66a538267fa88dd8260e864a5c8d84d3c49c5262fa6bdb6e0805",
}


def build(gmt: Path, name: str) -> None:
    raw = gmt.read_bytes()
    found = hashlib.sha256(raw).hexdigest()
    if found != SHA256[name]:
        raise SystemExit(f"{gmt}: sha256 {found} is not that of the release file for {name}")
    rows = [line.split("\t") for line in raw.decode("utf-8").splitlines() if line]
    if len(rows) != 50:
        raise SystemExit(f"{gmt}: {len(rows)} sets, expected 50")
    text = "".join("\t".join([r[0], "", *r[2:]]) + "\n" for r in rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{name}.gmt.gz"
    with gzip.GzipFile(out, "wb", mtime=0) as f:  # mtime 0: the same bytes on every build
        f.write(text.encode())
    genes = {g for r in rows for g in r[2:]}
    print(f"{out.name}: {len(rows)} sets, {len(genes):,} genes, {out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    build(Path(sys.argv[1]), "hallmark_human")
    build(Path(sys.argv[2]), "hallmark_mouse")
