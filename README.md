# Clustering-GaiaDR2

[![CI](https://github.com/kanti92/Clustering-GaiaDR2/actions/workflows/ci.yml/badge.svg)](https://github.com/kanti92/Clustering-GaiaDR2/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Unsupervised, density-based clustering (DBSCAN, OPTICS and HDBSCAN) of Gaia DR2
astrometry and kinematics.

`gaiaclust` is a tested Python package that cleans a Gaia DR2 sample with the quality
criteria recommended for that release, builds a standardised feature space (Cartesian
positions and proper motions, or Galactic space velocities), runs the three
density-based algorithms and compares their outputs to separate robust members from
borderline ones. The code behind it was used in two refereed papers that I co-authored,
one on the membership of a star-forming region and one on kinematic substructure in the
solar neighbourhood (see [Results](#results)).

## Why density-based clustering on Gaia

Young stars born in the same molecular cloud share their position and their space
motion for a few million years, and stars trapped by the same dynamical feature of the
Galaxy share their velocity. In Gaia data both appear as overdensities on top of a much
larger population of unrelated field stars. Density-based algorithms are a natural tool
to pick them out, since they need no prior number of clusters, do not assume Gaussian
shapes and label sparse field stars as noise. Each algorithm has its own biases (DBSCAN
assumes a single density, OPTICS and HDBSCAN follow density gradients), so comparing the
three gives a more robust selection than any of them alone.

## Method

1. **Quality cuts** (`gaiaclust.quality`). Duplicated `source_id`s are removed and the
   sources must have more than 7 visibility periods, a parallax signal-to-noise ratio
   above 10 and a renormalised unit weight error (RUWE) below 1.4, following Lindegren et
   al. (2018) and the DR2 RUWE technical note. The RUWE is read from the catalogue, or
   computed from the unit weight error and a `u0(G, BP-RP)` table. The unit-weight-error
   and BP/RP flux excess criteria of Lindegren et al. (2018) can be switched on as well.
2. **Features** (`gaiaclust.features`, `gaiaclust.kinematics`). Three feature sets are
   provided, each scaled to zero mean and unit variance before clustering.
   - `membership`, the Cartesian position `X, Y, Z` (from `d = 1 / parallax`) and the
     proper motions `pmra, pmdec`.
   - `kinematic`, the space velocities `U, V`, the peculiar velocity
     `Vpec = sqrt(U² + V² + W²)`, the Toomre velocity `VToomre = sqrt(U² + W²)` and
     `VΔE = sqrt(U² + 2V²)`, with `U, V, W` computed by Astropy from the astrometry and a
     zero radial velocity when none is measured.
   - `sky`, the sky position, parallax and proper motions.
3. **Clustering** (`gaiaclust.clustering`), with the scikit-learn implementations.
   - DBSCAN with a given `eps`, or an `eps` taken automatically from the knee of the
     sorted k-distance curve.
   - OPTICS, with clusters cut from the reachability plot at a given (or automatic)
     `eps`, or with the steepness-based `xi` extraction.
   - HDBSCAN with a membership-probability threshold, up to 1 (only members with 100 %
     probability).
4. **Selection and consensus**. For each algorithm the cluster of interest is the one
   holding most of a control sample of known members, the one containing a given host
   star, or the largest one. The member lists of the three algorithms are merged into a
   *combined* sample, each source with a DOH flag (for example `YNY`, found by DBSCAN
   and HDBSCAN but not OPTICS). The *common* sample is the set of `YYY` sources.

## Results

### 1. Members of the ρ Ophiuchi star-forming region

Cánovas, Cantero et al. 2019, A&A,
*Census of ρ Oph candidate members from Gaia Data Release 2*
([arXiv:1902.07600](https://arxiv.org/abs/1902.07600)).

The paper queried a 3.5° cone around (α, δ) = (247.0°, −24.0°) with
5 < ϖ < 9 mas and ϖ/σϖ > 10, which after the quality cuts gave a Gaia sample of 2300
sources. A control sample of 188 known members served as a reference. The three
algorithms were run in the standardised `X, Y, Z, pmra, pmdec` space, with `eps` taken
from the k-distance curve (DBSCAN) and from the end of the main valley of the
reachability plot (OPTICS), and with a membership probability of 1 for HDBSCAN. On
average each algorithm recovered about 84 % of the control sample. OPTICS and HDBSCAN
also found a smaller secondary cluster with proper motions close to those of Upper
Scorpius.

Published numbers (Table 2 and Sect. 3.5 of the paper):

| Algorithm | mPts or mCls | eps | Main cluster | Control recovered |
|---|---:|---:|---:|---:|
| DBSCAN | 100 / 130 / 160 | 0.373 / 0.418 / 0.455 | 492 / 524 / 552 | 82.4 / 83.0 / 84.0 % |
| OPTICS | 14 / 16 / 18 | 0.245 / 0.259 / 0.265 | 451 / 494 / 497 | 83.5 / 83.5 / 84.6 % |
| HDBSCAN | 21 / 35 / 50 | probability = 1 | 427 / 502 / 462 | 81.4 / 86.7 / 84.0 % |

Merging DBSCAN (mPts = 100), OPTICS (mPts = 14) and HDBSCAN (mCls = 21) gave a combined
sample of 532 sources and a common sample of 391 sources, 148 of them in the control
sample. Of the 243 common sources outside the control sample, 166 had no entry in
SIMBAD at the time and were presented as new candidate members.

**Reproduction with this package (pending).** `examples/reproduce_rho_oph.py` downloads
the same Gaia sample from the public archive (the DR2 cone joined to the DR2 RUWE table),
applies the same cuts, runs the nine configurations of Table 2 and builds the combined
and common samples, writing a figure and a JSON file with every number next to the
published one. Its pure parts (queries, cuts, clustering and figure) are tested on
synthetic data, but the full run against the archive has not been completed yet, so no
reproduced numbers are reported here. Some differences are expected even then, since
the paper used `pyclustering` for OPTICS and the `hdbscan` package, while this code uses
the scikit-learn implementations, and the 188-source control sample is not distributed
with this repository.

### 2. White dwarfs in the Hercules stream

Torres, Cantero et al. 2019, A&A Letters,
*Gaia DR2 white dwarfs in the Hercules stream*
([arXiv:1908.02972](https://arxiv.org/abs/1908.02972)).

This letter studied the Gaia DR2 white dwarfs within 100 pc, previously classified into
thin-disk, thick-disk and halo populations. White dwarfs have no Gaia radial velocities,
so `U, V, W` were derived from the astrometry alone. An overdensity of thick-disk white
dwarfs appeared in the UV plane, in a box centred on (U, V) = (−55, −50) km/s with a size
of (60, 50) km/s. HDBSCAN was applied inside that box to the standardised
`U, V, Vpec, VToomre, VΔE` space, with a minimum cluster size between 10 and 30 and a
membership probability above 0.9. Besides a main group of about 400 field thin-disk
white dwarfs, it found three substreams.

| Substream | White dwarfs | (U, V) [km/s] |
|---|---:|---|
| Her a | 19 | (−59 ± 2, −55 ± 3) |
| Her b | 18 | (−69 ± 2, −41 ± 2) |
| Her c | 20 | (−30 ± 2, −51 ± 1) |

The classified white dwarf sample comes from separate work and is not available in a
form that this repository could download, so this result is not re-run here. The same
analysis is available as `gaiaclust kinematics`, and the test suite checks it on a
synthetic sample with three injected substreams.

## Installation

```bash
git clone https://github.com/kanti92/Clustering-GaiaDR2.git
cd Clustering-GaiaDR2
python -m pip install -e ".[dev]"          # add ",query" to download Gaia data
```

Python 3.10 or newer is required. The core dependencies are NumPy, pandas,
scikit-learn (1.3 or newer, which ships HDBSCAN), Matplotlib and Astropy. The optional
`query` extra installs `astroquery`.

## Usage

### Quickstart on synthetic data

The demo draws a reproducible synthetic cone (3000 field stars and a young group of 80
stars around a host star), runs the full membership pipeline and writes the results.

```bash
gaiaclust demo --out demo_output
```

```text
input                           3085
unique source_id                3080
visibility_periods > 7          3002
parallax S/N > 10               2217
RUWE < 1.4                      2159

dbscan   clusters=4   noise=1778   selected=0 (host) members=74
optics   clusters=6   noise=2047   selected=0 (host) members=74
hdbscan  clusters=2   noise=389    selected=0 (host) members=64

common=64 combined=74 uncommon=10

purity / completeness against the injected group
  dbscan   1.00 / 1.00
  optics   1.00 / 1.00
  hdbscan  1.00 / 0.86
  common   1.00 / 0.86
```

![Diagnostic figure of the synthetic demo](docs/demo_membership.png)

*Output of `gaiaclust demo`. Grey points are the synthetic sources that pass the quality
cuts, orange points are the members found by all three algorithms, blue points are found
by only some of them, and the star marks the host star.*

The output directory holds the clustered catalogue with one label column per method,
one CSV per member list (`members_dbscan.csv`, `common.csv`, `combined.csv`,
`uncommon.csv`, ...), a `summary.json` with every parameter and count, and the
diagnostic figure. The synthetic field is a toy model in which the group is well
separated from the field, so these scores only show that the pipeline works end to end.

### Membership of a star-forming region

```bash
gaiaclust query --ra 247.0 --dec -24.0 --radius 1.0 --min-parallax 5 --max-parallax 9 \
    --min-parallax-snr 10 --ruwe-table gaiadr2.ruwe --out cone.csv
gaiaclust run --input cone.csv --out results/region \
    --dbscan-min-samples 100 --dbscan-eps 0.373 \
    --optics-min-samples 14 --optics-eps 0.245 \
    --hdbscan-min-cluster-size 21 --hdbscan-min-probability 1.0
```

Every threshold and algorithm parameter is a command-line option (`gaiaclust run
--help`). `--control known_members.csv` (a CSV with a `source_id` column) selects for
each algorithm the cluster holding most known members and reports how many of them are
recovered. Without it the largest cluster is kept. Large cones can exceed the time limit
of the Gaia archive, in which case `gaiaclust.query.cone_tiles` splits them into tiles,
as done in `examples/reproduce_rho_oph.py`.

### Kinematic groups

```bash
gaiaclust kinematics --input white_dwarfs.csv --out results/hercules \
    --box-u -55 --box-v -50 --box-du 60 --box-dv 50 \
    --min-cluster-size 15 --min-probability 0.9
```

The input needs `ra, dec, parallax, pmra, pmdec`. The command writes the sources in the
box with their HDBSCAN labels and a table of groups with their mean U and V.

### Host-star mode

The first version of this code (2018) also searched for the young groups around
individual Herbig Ae/Be stars. That mode is still available. With `--host-ra` and
`--host-dec` the cluster that contains the host star is selected for each algorithm,
with a fallback to the nearest cluster when the star itself does not pass the cuts.

```bash
gaiaclust run --input cone.csv --out results/host --host-ra 239.65375 --host-dec -22.95444
```

### Python API

```python
import pandas as pd
from gaiaclust import PipelineConfig, find_kinematic_groups, run_pipeline

cone = pd.read_csv("cone.csv")
config = PipelineConfig(
    dbscan_min_samples=100,
    dbscan_eps=0.373,
    optics_min_samples=14,
    optics_eps=0.245,
    hdbscan_min_cluster_size=21,
    hdbscan_min_probability=1.0,
)
result = run_pipeline(cone, config=config)
print(result.quality)
print(result.comparison.summary())  # common, combined, uncommon and DOH flags

data, groups = find_kinematic_groups(pd.read_csv("white_dwarfs.csv"))
```

## Project layout

```text
Clustering-GaiaDR2/
├── src/gaiaclust/
│   ├── quality.py      # DR2 quality criteria as pure DataFrame masks, RUWE, apply_quality_cuts
│   ├── features.py     # distance, XYZ, proper motions, H_G, M_G, colour, feature sets, scaling
│   ├── kinematics.py   # U, V, W from astrometry, Vpec, VToomre, VΔE, UV box, kinematic search
│   ├── clustering.py   # DBSCAN / OPTICS / HDBSCAN, eps estimate, selection, DOH comparison
│   ├── query.py        # ADQL cone search (parallax window, RUWE join, tiles), astroquery fetch
│   ├── synthetic.py    # synthetic cone with a young group, synthetic kinematic substreams
│   ├── plotting.py     # six-panel diagnostic figure
│   ├── pipeline.py     # end-to-end membership pipeline and outputs
│   └── cli.py          # gaiaclust run / kinematics / demo / query
├── examples/
│   └── reproduce_rho_oph.py   # re-runs the ρ Oph analysis on the public Gaia archive
├── tests/              # pytest suite, runs in a few seconds
├── docs/               # README figures
└── .github/workflows/  # lint and tests on Python 3.10 to 3.12
```

## Development

```bash
ruff check . && ruff format --check .
pytest
```

The tests cover the quality criteria on hand-built rows with known outcomes, the derived
quantities and space velocities against analytic values and round trips, the recovery of
synthetic groups and substreams, the cluster selection, the DOH comparison, the ADQL
builder, the reproduction script on synthetic data and the command line interface.

## History

The code started in 2018 during my traineeship at the European Space Agency (ESAC,
Madrid), where it was written for the ρ Oph census and for the search of young groups
around Herbig Ae/Be stars, and it was later used for the Hercules stream letter. This
repository is a 2026 re-implementation of that research code as a tested package. It
keeps the scientific logic (the same quality criteria, feature spaces, algorithms and
comparison of their members) and replaces the rest. All three algorithms now come from
scikit-learn instead of the separate `hdbscan` and `pyclustering` packages used at the
time, `eps` can also be estimated automatically, and the package adds a command line
interface, synthetic data generators and a test suite. The published numbers above
belong to the papers, and numbers obtained with this code are labelled as such.

## References

- Cánovas, H., Cantero, C., et al. 2019, A&A, *Census of ρ Oph candidate members from
  Gaia Data Release 2*, [arXiv:1902.07600](https://arxiv.org/abs/1902.07600).
- Torres, S., Cantero, C., et al. 2019, A&A Letters, *Gaia DR2 white dwarfs in the
  Hercules stream*, [arXiv:1908.02972](https://arxiv.org/abs/1908.02972).
- Gaia Collaboration, Brown et al. 2018, A&A 616, A1.
- Lindegren et al. 2018, A&A 616, A2.
- Arenou et al. 2018, A&A 616, A17.
- Ester et al. 1996, KDD-96 (DBSCAN).
- Ankerst et al. 1999, SIGMOD (OPTICS).
- Campello, Moulavi and Sander 2013, PAKDD (HDBSCAN).

## License

MIT, see [LICENSE](LICENSE).
