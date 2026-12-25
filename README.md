<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/DarkOxygen123/Polariseq/main/docs/assets/banner-dark.svg">
    <img src="https://raw.githubusercontent.com/DarkOxygen123/Polariseq/main/docs/assets/banner-light.svg" alt="Polariseq. Atlas-scale single-cell analysis on the computer you have." width="100%">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%E2%80%933.14-3E7FC1?labelColor=2E3340" alt="Python 3.10 to 3.14">
  <img src="https://img.shields.io/badge/platforms-macOS%20%C2%B7%20Linux%20%C2%B7%20Windows-3E7FC1?labelColor=2E3340" alt="macOS, Linux and Windows">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-3E7FC1?labelColor=2E3340" alt="PolyForm Noncommercial 1.0.0"></a>
  <a href="https://github.com/DarkOxygen123/Polariseq/actions"><img src="https://img.shields.io/github/actions/workflow/status/DarkOxygen123/Polariseq/ci.yml?branch=main&label=CI&labelColor=2E3340" alt="CI status"></a>
  <a href="https://darkoxygen123.github.io/Polariseq/"><img src="https://img.shields.io/badge/docs-darkoxygen123.github.io-3E7FC1?labelColor=2E3340" alt="Documentation"></a>
</p>

<p align="center">
  <a href="#install"><b>Install</b></a> &nbsp;·&nbsp;
  <a href="https://darkoxygen123.github.io/Polariseq/QUICKSTART/"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="https://darkoxygen123.github.io/Polariseq/"><b>Documentation</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/DarkOxygen123/Polariseq/tree/reproduce"><b>Reproduce</b></a>
</p>

Polariseq analyzes RNA-seq data, from raw counts to clusters, marker genes, differences between conditions
and pathways. It is a Python package with a Rust core, for biologists and analysts whose datasets have
outgrown their computer. Before it reads a file, it works out how much memory and disk each step needs. If
the counts do not fit in memory, it keeps them on disk and runs the same code. A few million cells fit on an
everyday computer, and tens of millions on one server node. It also tests bulk RNA-seq count tables.

## An atlas on a laptop

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/DarkOxygen123/Polariseq/main/docs/assets/hero_dark.png">
    <img src="https://raw.githubusercontent.com/DarkOxygen123/Polariseq/main/docs/assets/hero_light.png" alt="UMAP of the 4.06 million cells of the human fetal atlas, coloured by cell type, with the laptop time and memory" width="100%">
  </picture>
</p>

| dataset | cells | machine | time | peak memory |
|---|---:|---|---:|---:|
| mouse brain (10x Genomics) | 1.3 million | laptop, 8 GB, 4 threads | 3.6 min | 3.2 GB |
| human fetal atlas (Cao et al. 2020) | 4.06 million | laptop, 8 GB, 4 threads | 5.9 min | 4.2 GB |

<sub>Quality control through clustering, out of core, with default settings and a 6 GB budget. Each figure is
the median of 3 runs. Memory is peak resident memory. The macOS physical footprint peaked at 3.9 GB and
5.7 GB. Scripts and results are on the <a href="https://github.com/DarkOxygen123/Polariseq/tree/reproduce"><code>reproduce</code></a>
branch.</sub>

## Install

```bash
pip install "polariseq[plot] @ git+https://github.com/DarkOxygen123/Polariseq.git"
```

Polariseq runs on Python 3.10 to 3.14, on macOS, Linux and Windows. pip compiles the Rust core and fetches
what the build needs, except a C compiler. On macOS, `xcode-select --install` gives you one. On Windows,
install the Build Tools for Visual Studio. Linux usually has one. `[plot]` adds the figures.
[Installation](https://darkoxygen123.github.io/Polariseq/install/) covers clusters and offline machines.

## Quick start

```python
import polariseq as ps

adata = ps.process_diskbacked("cells.h5ad", min_genes=200, min_cells=3)  # raw counts to clusters
ps.tl.umap(adata)
ps.tl.rank_genes_groups(adata, groupby="leiden")
print(ps.get.markers(adata, n=5))
ps.pl.umap(adata, color="leiden", save="umap.png")
```

[A first analysis](https://darkoxygen123.github.io/Polariseq/QUICKSTART/) does the same one step at a time.

## Documentation

| | |
|---|---|
| [How-to guides](https://darkoxygen123.github.io/Polariseq/how-to/) | one task each, from doublets and batches to bulk RNA-seq and pathways |
| [Choose the methods](https://darkoxygen123.github.io/Polariseq/how-to/choosing-methods/) | which normalization, test or trajectory method to take |
| [API reference](https://darkoxygen123.github.io/Polariseq/api/) | every function with its arguments, defaults and an example |
| [Background](https://darkoxygen123.github.io/Polariseq/background/) | how the planning, the out-of-core analysis and the bulk tests work |
| [Methods](https://darkoxygen123.github.io/Polariseq/METHODS/) | the algorithms, the papers they follow, and the checks against other tools |
| [Rust crates](https://darkoxygen123.github.io/Polariseq/rust/) | the Rust core used directly |
| [Reproduce](https://github.com/DarkOxygen123/Polariseq/tree/reproduce) | the benchmark scripts and their results |

For a question or a bug, [open an issue](https://github.com/DarkOxygen123/Polariseq/issues). Say what you ran
and what happened, and add the output of `python -c "import polariseq as ps; print(ps.get_build_info())"`.

## Citation

If you use Polariseq, or results produced with it, cite it with the version you used. The citation is in
[CITATION.cff](CITATION.cff), and GitHub's "Cite this repository" button gives it in APA and BibTeX:

> Uthamkumar M, Dutta A, Basak T. Polariseq: atlas-scale single-cell analysis on the computer you have.
> Version 0.2.2 (2026). https://github.com/DarkOxygen123/Polariseq

## License

Polariseq is released under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
with additional terms, all in [LICENSE](LICENSE):

- **Free for noncommercial use**: academic research, teaching, and use by universities, research
  institutes and nonprofit organizations, whatever their funding, as long as the work is not a paid
  service or product for a company.
- **Keep the notices**: copies and changed versions carry [LICENSE](LICENSE) and
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and a changed version says it is based on Polariseq.
- **Cite it**: work that uses Polariseq cites it (see [Citation](#citation)).
- **Commercial use requires an agreement with the authors**, including use inside a company and analyses
  run as a paid service. Contact: trayambak@iitmandi.ac.in.

Some steps follow code published by others under permissive licences; those projects and their licences
are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Copyright (C) 2026 Uthamkumar M, Abhi Dutta and Trayambak Basak.
