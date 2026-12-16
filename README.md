# Can clique topology tell a shared map from a remapped one?

Course project for *Topological Data Analysis*, University of Fribourg, Autumn 2026
(instructor: Dr. Elena Xinyi Wang).

Giusti et al. (2015) showed that correlations between hippocampal place cells have a *geometric* structure,
detectable with clique topology, during exploration and also during REM sleep. Clique topology ignores which
cell is which, though. This project asks whether it can tell REM activity that **reuses the waking map** from
REM activity that uses a **different (remapped) map**, using simulated place cells where the answer is known.

- **H1:** clique topology classifies both REM conditions as geometric and cannot tell them apart.
- **H2:** a cell-by-cell comparison of positions on a map built from waking activity can.

## Results in brief

| | REM-same | REM-remapped | Test |
|---|---|---|---|
| Clique topology: classified geometric | 50/50 rats | 50/50 rats | top-whisker test vs geometric controls |
| Clique topology: paired difference $\bar\beta_1$ / $\bar\beta_2$ / $\bar\beta_3$ | | $-0.04$ / $+0.04$ / $-0.02$ | Wilcoxon, $p = 0.09$ / $0.69$ / $0.56$ |
| Waking map: median shift per cell | 3.9 cm | 30.9 cm | larger in 20/20 rats, Wilcoxon $p = 1.9 \times 10^{-6}$ |

**H1 and H2 are both supported.** Clique topology detects that *some* map is present but not *which* one.
Comparing each cell's position on the waking map separates the two conditions in every simulated rat. The
remapped shifts are underestimated (true median 62 cm), because activity patterns never seen awake are placed
towards the centre of the map.

## Approach

1. **Simulation** (`src/simulate.py`). 60 place cells with Gaussian fields ($\sigma$ = 8–15 cm, peak 15–25 Hz,
   background 0.1 Hz) in a 1.5 m × 1.5 m arena; a smooth random walk at 20 cm/s; in each time step
   $\Delta t = 10$ ms a cell spikes with probability $P = \text{rate} \times \Delta t$; 15 min per condition.
   - **wake:** path A, original fields
   - **REM-same:** independent path B, same fields
   - **REM-remapped:** path B, field centres permuted between cells (each cell keeps its own width and peak)
2. **Part 1: clique topology** (Giusti et al. 2015). For every pair of cells, the normalised cross-correlation

   $$C_{ij} = \frac{\max(n_{ij},\, n_{ji})}{r_i\, r_j\, T\, \tau_{\max}}, \qquad \tau_{\max} = 1\ \text{s},$$

   where $n_{ij}$ is the number of times cell $j$ spikes within $\tau_{\max}$ after a spike of cell $i$, $r_i$ is
   the mean firing rate and $T$ the recording length. The denominator is the count expected by chance, so
   $C_{ij} > 1$ means the two cells fire together more often than chance. Pairs are added from highest to lowest
   $C_{ij}$ (order complex) → Betti curves $\beta_1$–$\beta_3$ for edge density $\rho \le 0.6$ (ripser) →
   integrated Betti values $\bar\beta_m$, compared with 100 geometric ($d = N$) and 1000 shuffled controls.
   Repeated for 50 simulated rats.
3. **Part 2: waking map.** Wake spikes in 250 ms bins (smoothed, square-rooted, scaled to unit length) → 2-D Isomap map
   (15 neighbours). REM bins are placed on the same map. Each cell's spot = spike-weighted mean map
   position; shift = distance between its REM and wake spots, compared with a relabelling control and with
   the true shift. Repeated for 20 simulated rats.

Only the order of the $C_{ij}$ enters the Betti curves, so relabelling the cells ($C' = PCP^\top$ for a
permutation matrix $P$) cannot change them; this
is checked numerically in `src/relabel_check.py`.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned because `ripser` and `gudhi` do not yet
support newer versions.

```bash
git clone https://github.com/olivialecomte/clique-topology-remapping.git
cd clique-topology-remapping
uv sync                                  # creates .venv with the exact versions in uv.lock
```

## Reproducing the results

Run from the project root. Every script is deterministic (fixed seeds).

| Step | Command | Output | Time |
|---|---|---|---|
| Simulate (seed 0) | `uv run python src/simulate.py` | `data/simulation_seed0.npz`, `figures/checkins/01_*` | seconds |
| Correlations | `uv run python src/correlations.py` | `figures/checkins/02_*` | seconds |
| Betti curves | `uv run python src/betti.py` | `figures/checkins/03_*` | seconds |
| Controls | `uv run python src/controls.py` | `data/controls_N60.npz`, `figures/checkins/04_*` | ~2 min |
| H1 over 50 rats | `uv run python src/compare_seeds.py` | `data/seeds_results.npz`, `figures/checkins/05_*` | ~3 min |
| Waking map | `uv run python src/waking_map.py` | `figures/checkins/08_*` | < 1 min |
| REM shifts (seed 0) | `uv run python src/rem_shifts.py` | `figures/checkins/09_*` | < 1 min |
| H2 over 20 rats | `uv run python src/compare_shifts_seeds.py` | `data/shift_seeds.npz`, `figures/checkins/11_*` | ~75 s |
| Relabelling check | `uv run python src/relabel_check.py` | printed | seconds |

Explanatory figures and animations: `src/remap_visual.py` (06), `src/panel_c_visual.py` (07),
`src/conditions_visual.py` (10), `src/animations.py` and `src/animations_compare.py` (`anim_*.gif`, not tracked;
the `anim_*_final.png` stills are).
Presentation panels: `src/slide_figures.py`, `src/slide_cross.py`, `src/slide_betti.py`,
`src/slide_waking_map.py` (written to `figures/slides/`, not tracked).

To explore the data in a notebook: `uv run jupyter lab`, then open `src/plots.ipynb`.

## Repository structure

```
src/
  simulate.py              path, place fields, spikes, three conditions, save/load
  correlations.py          Giusti's C_ij and field distances
  betti.py                 order complex → Betti curves, integrated Betti values
  controls.py              geometric and shuffled controls, top-whisker test
  compare_seeds.py         H1 across 50 simulated rats (paired Wilcoxon)
  waking_map.py            population vectors → Isomap waking map, error vs true position
  rem_shifts.py            REM on the waking map, per-cell shifts, relabelling control
  compare_shifts_seeds.py  H2 across 20 simulated rats (paired Wilcoxon)
  relabel_check.py         relabelling cells leaves the Betti curves unchanged
  *_visual.py, animations*.py, slide_*.py   explanatory figures, GIFs, slide panels
  plots.ipynb              scratch notebook
data/                      saved simulation, controls and per-rat results (.npz)
figures/checkins/          analysis figures 01–11 and animation stills
pyproject.toml, uv.lock    environment
```

## References

1. Giusti, C., Pastalkova, E., Curto, C. & Itskov, V. (2015). Clique topology reveals intrinsic geometric
   structure in neural correlations. *PNAS* 112(44), 13455–13460. arXiv:1502.06172.
2. Gardner, R. J. et al. (2022). Toroidal topology of population activity in grid cells. *Nature* 602, 123–128.
3. Chaudhuri, R., Gerçek, B., Pandey, B., Peyrache, A. & Fiete, I. (2019). The intrinsic attractor manifold
   and population dynamics of a canonical cognitive circuit across waking and sleep. *Nat. Neurosci.* 22,
   1512–1520.

## License

MIT, see [LICENSE](LICENSE).
