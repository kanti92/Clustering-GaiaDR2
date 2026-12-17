# GaiaDR2-Herbig-clustering

[![CI](https://github.com/kanti92/GaiaDR2-Herbig-clustering/actions/workflows/ci.yml/badge.svg)](https://github.com/kanti92/GaiaDR2-Herbig-clustering/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Unsupervised, density-based clustering of Gaia DR2 astrometry to find the young stellar
groups that surround Herbig Ae/Be stars.

`herbigclust` takes a Gaia cone around a star, cleans it with the astrometric and
photometric quality criteria recommended for DR2, and searches the five-dimensional space
of position, parallax and proper motion with three algorithms (DBSCAN, OPTICS and
HDBSCAN). It then keeps the group that contains the host star and compares the member
lists of the three methods to separate robust members from borderline ones.

![Diagnostic figure of the synthetic demo](docs/demo_diagnostics.png)

*Output of `herbigclust demo` on a synthetic field. Grey points are the Gaia-like sources
that pass the quality cuts, orange points are the members found by all three algorithms,
blue points are found by only some of them, and the star marks the host.*

## Scientific motivation

Herbig Ae/Be stars are young (a few Myr), intermediate-mass (about 2 to 10 solar masses)
pre-main-sequence stars. They rarely form alone. Many of them sit in, or near, a group of
lower-mass stars born from the same molecular cloud, and those siblings share the
distance and the space motion of the Herbig star. Finding them tells us about the
environment in which intermediate-mass stars form and about the clustering of star
formation.

Gaia DR2 measured positions, parallaxes and proper motions for more than a billion stars.
Around each Herbig star the co-moving siblings appear as an overdensity in
(ra, dec, parallax, pmra, pmdec), on top of a much larger population of unrelated field
stars. Density-based clustering is a natural tool to pick out such overdensities, since
it needs no prior number of clusters and labels sparse field stars as noise.

## Method

1. **Quality cuts** (`herbigclust.quality`). Duplicated `source_id`s are removed and the
   sources must have more than 7 visibility periods, a parallax signal-to-noise ratio
   above 10 and a renormalised unit weight error (RUWE) below 1.4. The RUWE is computed
   from the unit weight error and a `u0(G, BP-RP)` normalisation table when the catalogue
   does not already provide it. The unit-weight-error criterion and the BP/RP flux excess
   criterion of Lindegren et al. (2018) are implemented as well and can be switched on.
2. **Features** (`herbigclust.features`). The clustering uses
   `ra, dec, parallax, pmra, pmdec`, each scaled to zero mean and unit variance. The
   distance, heliocentric XYZ, total proper motion, reduced proper motion `H_G`,
   absolute magnitude `M_G` and `BP-RP` colour are derived for the diagnostic plots.
3. **Clustering** (`herbigclust.clustering`), with scikit-learn implementations.
   - DBSCAN, with `eps` read from the sorted k-distance curve.
   - OPTICS, with clusters cut from the reachability plot at a given `eps` (the
     steepness-based `xi` extraction is also available).
   - HDBSCAN, optionally discarding members with a low membership probability.

   In the original analysis `eps` was read by eye at the point where the dense group
   gives way to the field. Here that choice is automated by taking the knee of the lower
   half of the sorted distance curve, and a fixed value can still be passed.
4. **Cluster selection**. For each method the group of the host star is the cluster that
   contains it. If the star itself was removed by the cuts or labelled as noise, the
   cluster with the member closest to it in the scaled space is used, and the largest
   cluster is the last resort.
5. **Consensus** (`compare_members`). The three member lists are merged into *combined*
   (found by any method), *common* (found by all of them) and *uncommon* (the rest).
   Common members are the most reliable candidates, while uncommon ones deserve a closer
   look.

## Installation

```bash
git clone https://github.com/kanti92/GaiaDR2-Herbig-clustering.git
cd GaiaDR2-Herbig-clustering
python -m pip install -e ".[dev]"          # add ",query" to download Gaia data
```

Python 3.10 or newer is required. The core dependencies are NumPy, pandas,
scikit-learn (1.3 or newer, which ships HDBSCAN), Matplotlib and Astropy. The optional
`query` extra installs `astroquery`.

## Quickstart

The demo draws a reproducible synthetic cone (3000 field stars and a young group of 80
stars around a host star), runs the full pipeline and writes the results.

```bash
herbigclust demo --out demo_output
```

```text
input                           3085
unique source_id                3080
visibility_periods > 7          3002
parallax S/N > 10               2217
RUWE < 1.4                      2159

dbscan   clusters=4   noise=1777   selected=0 (host) members=74
optics   clusters=5   noise=2032   selected=0 (host) members=74
hdbscan  clusters=2   noise=124    selected=0 (host) members=67

common=67 combined=74 uncommon=7

purity / completeness against the injected group
  dbscan   1.00 / 1.00
  optics   1.00 / 1.00
  hdbscan  1.00 / 0.91
  common   1.00 / 0.91
```

The output directory holds the clustered catalogue with one label column per method,
one CSV per member list (`members_dbscan.csv`, `common.csv`, `combined.csv`,
`uncommon.csv`, ...), a `summary.json` with every parameter and count, and the
diagnostic figure `diagnostics.png`.

The synthetic field is a toy model in which the group is well separated from the field,
so these scores show that the pipeline works end to end. They are not a measure of
performance on real Gaia data.

## Usage on a real Gaia cone

Download a one-degree DR2 cone around a Herbig Ae/Be star (here HD 143006) from the ESA
Gaia archive, then run the analysis.

```bash
herbigclust query --ra 239.65375 --dec -22.95444 --radius 1.0 --out hd143006_cone.csv
herbigclust run --input hd143006_cone.csv --ra 239.65375 --dec -22.95444 \
    --u0-table table_u0_g_col.txt --out results/hd143006
```

The DR2 `gaia_source` table has no RUWE column, so `--u0-table` points to the `u0(G,
BP-RP)` table distributed by the Gaia collaboration with the DR2 RUWE technical note
(Lindegren 2018). The table is not included in this repository. Without it the RUWE cut is
skipped with a warning. Use `herbigclust query --dry-run` to print the ADQL query instead
of running it. Every threshold and algorithm parameter is a command-line option, listed
by `herbigclust run --help`.

The same pipeline is available from Python.

```python
import pandas as pd
from herbigclust import PipelineConfig, run_pipeline

cone = pd.read_csv("hd143006_cone.csv")
config = PipelineConfig(u0_table="table_u0_g_col.txt", dbscan_min_samples=19)
result = run_pipeline(cone, host={"ra": 239.65375, "dec": -22.95444}, config=config)

print(result.quality)
print(result.comparison.summary())
result.comparison.common.to_csv("common_members.csv", index=False)
```

The building blocks (`apply_quality_cuts`, `add_features`, `standardize`, `run_dbscan`,
`run_optics`, `run_hdbscan`, `select_cluster`, `compare_members`) can also be used on
their own.

## Project layout

```text
GaiaDR2-Herbig-clustering/
├── src/herbigclust/
│   ├── quality.py      # DR2 quality criteria as pure DataFrame masks, RUWE, apply_quality_cuts
│   ├── features.py     # distance, XYZ, proper motions, H_G, M_G, colour, standardisation
│   ├── clustering.py   # DBSCAN / OPTICS / HDBSCAN, eps estimation, selection, consensus
│   ├── query.py        # ADQL cone-search builder and optional astroquery download
│   ├── synthetic.py    # reproducible synthetic cone with a young moving group
│   ├── plotting.py     # six-panel diagnostic figure
│   ├── pipeline.py     # end-to-end run_pipeline and write_outputs
│   └── cli.py          # herbigclust run / demo / query
├── tests/              # pytest suite, runs in a few seconds
├── docs/               # README figure
└── .github/workflows/  # lint and tests on Python 3.10 to 3.12
```

## Development

```bash
ruff check . && ruff format --check .
pytest
```

The tests cover the quality criteria on hand-built rows with known outcomes, the derived
quantities against analytic values, the recovery of the synthetic group by each
algorithm, the cluster selection and comparison logic, the ADQL builder and the command
line interface.

## Background and history

This project started in 2018 during my traineeship at the European Space Agency (ESA,
Madrid), where I adapted density-based clustering to Gaia DR2 data around Herbig Ae/Be
stars. The original analysis identified 166 new candidate members (about 50 % more than
previous catalogues), a result obtained with the original notebooks and per-target
parameter choices and not reproduced here.

The code in this repository is a 2026 re-implementation of that 2018 research code. It
keeps the scientific logic of the original (the same quality criteria and thresholds, the
same clustering space and the three algorithms with the comparison of their members),
and replaces the rest with a tested package. The main changes are scikit-learn
implementations of all three algorithms instead of the separate `hdbscan` and
`pyclustering` packages, an automatic `eps` estimate instead of a value read by eye, the
selection of the host star's cluster instead of a cluster index chosen by hand, a
synthetic data generator, a command line interface and a test suite. Several bugs of the
original code were fixed along the way.

## References

- Gaia Collaboration, Brown et al. 2018, A&A 616, A1, *Gaia Data Release 2. Summary of the
  contents and survey properties*.
- Lindegren et al. 2018, A&A 616, A2, *Gaia Data Release 2. The astrometric solution*.
- Arenou et al. 2018, A&A 616, A17, *Gaia Data Release 2. Catalogue validation*.
- Ester et al. 1996, KDD-96, *A density-based algorithm for discovering clusters in large
  spatial databases with noise* (DBSCAN).
- Ankerst et al. 1999, SIGMOD, *OPTICS. Ordering points to identify the clustering
  structure*.
- Campello, Moulavi and Sander 2013, PAKDD, *Density-based clustering based on
  hierarchical density estimates* (HDBSCAN).

## License

MIT, see [LICENSE](LICENSE).
