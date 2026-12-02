<!-- header:start -->
<p align="center">
  <img src="assets/banner.png" alt="turboai-multifidelity" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ignaciofuertecarrasco/turboai-multifidelity/actions/workflows/ci.yml"><img src="https://github.com/ignaciofuertecarrasco/turboai-multifidelity/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/OpenFOAM-56%20fine--mesh%20runs-0b5394" alt="OpenFOAM 56 fine-mesh runs">
  <img src="https://img.shields.io/badge/scikit--learn-GP-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn GP">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a" alt="license MIT"></a>
</p>

<p align="center">
  <sub>Part of <a href="https://ignaciofuertecarrasco.github.io/cax-portfolio/"><b>One turbine vane, the whole CAX chain</b></a>: twelve small open-source projects around one public turbine benchmark</sub><br>
  <sub><a href="https://github.com/ignaciofuertecarrasco/TurboAI">CFD</a> · <a href="https://github.com/ignaciofuertecarrasco/openfoam-viscous-work">viscous work</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-surrogates">surrogates</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-shape-ml">shape ML</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-damage">damage</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-agent">agent</a> · <a href="https://github.com/ignaciofuertecarrasco/vane-thermomech">CAD → FEA → CAM</a> · <a href="https://github.com/ignaciofuertecarrasco/cax-components">components</a> · <a href="https://github.com/ignaciofuertecarrasco/vane-incidence">incidence</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-neural-operator">neural operator</a> · <b>multi-fidelity</b> · <a href="https://github.com/ignaciofuertecarrasco/turboai-agent-eval">agent evaluation</a></sub>
</p>
<!-- header:end -->

**Multi-fidelity Gaussian processes for the LS-89 turbine cascade: 152 coarse-mesh OpenFOAM runs (low fidelity),
56 fine-mesh runs (high fidelity), and an honest answer to the question every simulation team asks: how few
expensive runs are enough, once the cheap ones are counted too?**

<!-- glance:start -->
## At a glance

| **0.19 pp** | **4 runs** | **½ the cost** | **8×** |
|:-:|:-:|:-:|:-:|
| loss error of the coarse mesh against the fine one: 40× the surrogate's own | of the fine mesh bring the loss error to 0.04 pp with co-kriging | for the same accuracy with a small budget, coarse runs counted | more accurate mass flow than a GP of all 32 fine runs |
<!-- glance:end -->


![fine against coarse mesh: the loss is shifted, the loading is not](results/figures/fidelity_gap.png)

## The question

Every surrogate in this series learns from CFD on the coarse TurboAI mesh: eight times cheaper per run than the fine
mesh, and good enough for trends. But it is not exact. Compared with the fine mesh it overestimates the loss
coefficient by 0.13 points at low exit Mach number, 0.2-0.3 points near choking and up to 0.47 points at the top of
the range, while the blade loading is the same on both meshes (above). A surrogate trained on coarse runs learns the
coarse mesh, not the flow, however well it is trained.

Can a few fine runs correct a model of many coarse runs, and is it cheaper than just running the fine mesh?

## How it works

* **Data.** Low fidelity: the 152 coarse runs of turboai-surrogates (128 Sobol training points, 24 test points;
  inputs P0, T0, exit Mach number, inlet angle). High fidelity: the same inputs on the fine mesh at the first 32
  training points and all 24 test points (`turboai_mf.campaign`). Solver cost measured from the logs: 281 s per
  coarse run, 2168 s per fine run (ratio 7.7).
* **Models** (`turboai_mf.models`), all Gaussian processes:
  * coarse runs only, used as they are;
  * fine runs only;
  * delta learning: coarse GP + a GP of the difference;
  * linear co-kriging (AR1, Kennedy & O'Hagan): fine = rho x coarse + a GP;
  * nonlinear co-kriging (NARGP, Perdikaris et al.): a GP whose inputs include the coarse prediction.
* **Protocol.** Each model is trained on 4 to 32 fine runs drawn at random from the 32 (30 draws per size) and
  tested on the 24 fine test runs. The coarse GP only knows the 128 coarse *training* runs (surrogate mode); a
  second mode, where a coarse run is made at the query point and corrected, is reported separately.
* **Cost study.** The comparison is repeated with 16, 32, 64 and 128 coarse runs, and every model is charged for all
  the runs it uses, in fine-run equivalents.

## Results

![learning curves](results/figures/learning_curves.png)

| loss error on the fine test runs [pp] | 4 fine runs | 8 | 12 | 32 |
|---|---|---|---|---|
| coarse runs only | 0.186 | 0.186 | 0.186 | 0.186 |
| fine runs only | 0.334 | 0.129 | 0.035 | 0.011 |
| linear co-kriging (+128 coarse) | **0.037** | 0.033 | 0.028 | 0.012 |

* **The data error dominates.** The coarse GP is wrong by 0.19 points for the fine mesh, about forty times its own
  interpolation error.
* **Four fine runs remove most of it.** Linear co-kriging gets to 0.037 points with four fine runs; fine runs alone
  need about twelve.
* **Mass flow: an order of magnitude.** 0.0005 kg/(s m) with four fine runs, against 0.004 for a GP of all 32 fine
  runs: the coarse mass flow is offset by an almost constant amount.

![accuracy against total cost](results/figures/cost_accuracy.png)

* **Counting every run, multi-fidelity is about half the cost below ten fine-run equivalents** (4 fine + 16 coarse
  runs = 6 equivalents for 0.036 points), and **worse above fifteen**, where every coarse run is a fine run not
  made. 16 coarse runs are as good as 128.
* **Correcting a coarse run at the query point is not better than the surrogate**: a single coarse run carries its
  own convergence noise, which a GP of 128 runs averages out.

So the method is worth it with a small budget of expensive runs, and the cost study shows where the line is.

## Limitations

* The high fidelity is a finer mesh, not better physics: both levels are fully turbulent RANS. In industry the gap
  between levels (2D to 3D, RANS to LES, CFD to rig) is larger and less regular; the method carries over, the
  numbers do not.
* 24 test points: differences of a few thousandths of a point between models are within the scatter.
* The cost ratio (7.7) includes running ten fine cases at once on twelve cores; one at a time it would be closer to
  5, which moves the cross-over slightly in favour of multi-fidelity.
* The fine runs are chosen at random; choosing them where the correction is most uncertain is the next step.

## Quick start

```bash
pip install -e .        # plus the turboai core package
bash scripts/run.sh python -m turboai_mf.models     # learning curves and cost study, from the data in data/ (~20 min)
bash scripts/run.sh python -m turboai_mf.figures
# the fine-mesh campaign itself (OpenFOAM, about 3 hours on 12 cores):
bash scripts/run.sh python -m turboai_mf.campaign run --workers 10
bash scripts/run.sh python -m turboai_mf.campaign collect
```

## Repository layout

```
turboai-multifidelity/
├── turboai_mf/
│   ├── campaign.py   fine-mesh runs at the chosen points, collection, solver cost from the logs
│   ├── models.py     the five models, both modes, learning curves and cost study
│   └── figures.py
├── data/             bc_v1.npz (coarse, from turboai-surrogates) and bc_v1_fine.npz (fine)
├── results/          learning_curve.json, cost.json, figures
├── scripts/run.sh    runs a command with OpenFOAM and the Python environment loaded
└── tests/
```

<!-- footer:start -->
## The series

| # | Project | Question |
|:-:|---|---|
| 1 | [TurboAI](https://github.com/ignaciofuertecarrasco/TurboAI) | OpenFOAM CFD of a transonic vane, checked against the wind tunnel, with a Python API |
| 2 | [openfoam-viscous-work](https://github.com/ignaciofuertecarrasco/openfoam-viscous-work) | Viscous heating in the rhoSimpleFoam energy equation, added as an fvOption |
| 3 | [turboai-surrogates](https://github.com/ignaciofuertecarrasco/turboai-surrogates) | How few CFD runs does a millisecond surrogate need? |
| 4 | [turboai-shape-ml](https://github.com/ignaciofuertecarrasco/turboai-shape-ml) | Gaussian processes or a graph network over blade shape? Design checked by CFD |
| 5 | [turboai-damage](https://github.com/ignaciofuertecarrasco/turboai-damage) | Where does a 0.4 mm defect hurt, and can a model tell without CFD? |
| 6 | [turboai-agent](https://github.com/ignaciofuertecarrasco/turboai-agent) | The toolbox as typed tools for an LLM agent (MCP) |
| 7 | [vane-thermomech](https://github.com/ignaciofuertecarrasco/vane-thermomech) | CAD → mesh → thermal, static and modal FEA of the cooled vane, CAM, ML data set |
| 8 | [cax-components](https://github.com/ignaciofuertecarrasco/cax-components) | CFD, FEA and a differentiable surrogate as Tesseract components |
| 9 | [vane-incidence](https://github.com/ignaciofuertecarrasco/vane-incidence) | What ±20° of off-design incidence does to loss, heat transfer and metal temperature |
| 10 | [turboai-neural-operator](https://github.com/ignaciofuertecarrasco/turboai-neural-operator) | Can a neural operator learn the whole flow field from the blade geometry alone? |
| 11 | **turboai-multifidelity** (this one) | Many coarse-mesh runs and a few fine-mesh runs: how few fine runs are enough? |
| 12 | [turboai-agent-eval](https://github.com/ignaciofuertecarrasco/turboai-agent-eval) | How well do small local LLMs use simulation tools, and what does a harness add? |

Overview page: https://ignaciofuertecarrasco.github.io/cax-portfolio/

## License

MIT, see [LICENSE](LICENSE). The LS-89 geometry and measurements are from T. Arts et al., VKI TN-174 (1990).
<!-- footer:end -->
