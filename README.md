# Quantum-VYVANSE

**Extended-release GPU acceleration and first-principles magnetic-anisotropy physics for Quantum ESPRESSO.**

[![License: GPL v2+](https://img.shields.io/badge/License-GPL%20v2%2B-blue.svg)](./LICENSE)

**Quantum-VYVANSE** is a `GPL-2.0-or-later` GPU-accelerated extension of [Quantum ESPRESSO](https://www.quantum-espresso.org) built on top of [Discovered Materials' `dm_qe`](https://github.com/discovered-materials/dm_qe) (`459623780`). It combines a full-stack CUDA/OpenACC acceleration engine for `pw.x` (noncollinear+SOC, collinear, and hybrid functionals) and `ph.x` with three net-new first-principles magnetic-materials capabilities:

1. **Smooth Variational Multicollinear PBE (`MC-PBE`)** with an exact dual-jet CUDA linear-response kernel.
2. **Single-Orientation Self-Consistent $K_1$ DFPT** with exact atomic site decomposition ($K_1 = \sum_I K_{1,I}$).
3. **Spherical Open-Core $4f$ + Rank-14 Pauli Orthogonalization Shift** coupled to an exact **14-spin-orbital $4f^n$ multiplet CI** solver for rare-earth permanent magnets ($\text{SmCo}_5$, 68-atom $\text{Nd}_2\text{Fe}_{14}\text{B}$).

Every optimization verifies exact physics parity against unmodified upstream Quantum ESPRESSO 7.6 GPU (`|ΔE| ≤ 3×10⁻⁸ Ry` across the noncollinear+SOC SCF and noncollinear+SOC hybrid suites) and reduces peak VRAM on large 64-atom magnetic supercells.

---

## Benchmarks vs. Upstream Quantum ESPRESSO 7.6 GPU

All benchmarks below compare **Quantum-VYVANSE** directly against **pinned unmodified upstream Quantum ESPRESSO 7.6 GPU** (`qe-7.6`, commit `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`) on an idle **NVIDIA H100 NVL (94 GiB)** using NVIDIA HPC SDK 25.5 / CUDA 12.9 (`--with-cuda-cc=90`), single MPI rank (`-np 1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) with default runtime settings, unless explicitly noted as CUDA MPS (`-np N -nk N`). Input decks, pseudopotentials, cutoffs (`ecutwfc`), $k$-meshes, and convergence thresholds (`conv_thr`) are bit-for-bit identical between upstream QE 7.6 and Quantum-VYVANSE. Full machine-readable JSON receipts are archived in [`results/`](./results/).

### 1. Noncollinear + Spin-Orbit Coupling (`pw.x` SCF, `-np 1 --omp 1`)

| Benchmark | Atoms / $k$-mesh / `nbnd` | Upstream QE 7.6 | Quantum-VYVANSE | Speedup | $\|\Delta E\|$ (Ry) | Peak VRAM (Upstream → VYVANSE) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `hcp_co_12` ($\mathbf{m}\parallel c$) | 2 at, $12\times12\times8$, 40 | 43.19 s (12 it) | **4.90 s** (10 it) | **8.82×** | `0.0e+00` | 1,987 → 3,365 MiB |
| `hcp_co_12` ($\mathbf{m}\parallel a$) | 2 at, $12\times12\times8$, 40 | 95.92 s (12 it) | **6.38 s** (10 it) | **15.03×** | `0.0e+00` | 1,989 → 3,791 MiB |
| `yco5_6` ($\mathbf{m}\parallel c$) | 6 at, $6\times6\times6$, 120 | 63.64 s (21 it) | **9.04 s** (16 it) | **7.04×** | `0.0e+00` | 2,407 → 5,411 MiB |
| `yco5_6` ($\mathbf{m}\parallel a$) | 6 at, $6\times6\times6$, 120 | 123.86 s (23 it) | **12.32 s** (17 it) | **10.05×** | `0.0e+00` | 2,409 → 6,427 MiB |
| `yfe11ti_2` ($\mathbf{m}\parallel c$) | 13 at, $2\times2\times2$, 224 | 77.49 s (46 it) | **11.84 s** (21 it) | **6.54×** | `3.0e-08` | 3,133 → 6,313 MiB |
| `yco5_10` ($\mathbf{m}\parallel c$) | 6 at, $10\times10\times8$, 120 | 150.75 s (19 it) | **15.04 s** (17 it) | **10.02×** | `1.0e-08` | 2,413 → 7,259 MiB |
| `yfe11ti_4` ($\mathbf{m}\parallel c$) | 13 at, $4\times4\times4$, 224 | 387.24 s (48 it) | **25.49 s** (20 it) | **15.19×** | `0.0e+00` | 3,249 → 9,283 MiB |
| `fe32_soc` ($\mathbf{m}\parallel z$) | 32 at, $2\times2\times2$, 320 | 99.09 s (32 it) | **17.32 s** (14 it) | **5.72×** | `3.0e-08` | 7,067 → 9,675 MiB |
| `fe64_soc` ($\mathbf{m}\parallel z$) | 64 at, $\Gamma$, 640 | 499.31 s (45 it) | **81.36 s** (15 it) | **6.14×** | `2.0e-08` | **21,413 → 21,179 MiB (−234 MiB)** |
| **9-Case Summary** | **Aggregate / Geo Mean** | **1,540.49 s** | **183.69 s** | **8.84× geomean** (8.39× agg) | **$\Delta\text{MAE} = 0.0000\text{ meV}$** | Receipts: [`vyvanse_soc_{core,large}.json`](./results/) |

<details>
<summary><strong>Optional CUDA MPS Multi-Pool Scaling (<code>-np N -nk N</code> on single H100 vs. single-rank Upstream QE 7.6)</strong></summary>

| Benchmark | MPS Ranks (`-nk`) | Upstream QE 7.6 (`-np 1`) | Quantum-VYVANSE (MPS) | Speedup | $\|\Delta E\|$ (Ry) | Peak VRAM |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `hcp_co_12/z` | 4 | 43.19 s | 5.42 s (10 it) | **7.97×** | `0.0e+00` | 8,262 MiB |
| `hcp_co_12/a90` | 4 | 95.92 s | 6.54 s (10 it) | **14.66×** | `0.0e+00` | 8,750 MiB |
| `yco5_6/z` | 4 | 63.64 s | 9.16 s (17 it) | **6.95×** | `0.0e+00` | 10,532 MiB |
| `yco5_6/a90` | 4 | 123.86 s | 11.81 s (18 it) | **10.49×** | `0.0e+00` | 11,398 MiB |
| `yfe11ti_2/z` | 2 | 77.49 s | **10.28 s** (20 it) | **7.54×** | `0.0e+00` | 7,592 MiB |
| `yco5_10/z` | 8 | 150.75 s | 15.29 s (17 it) | **9.86×** | `1.0e-08` | 21,324 MiB |
| `yfe11ti_4/z` | 4 | 387.24 s | **24.05 s** (20 it) | **16.10×** | `0.0e+00` | 17,096 MiB |
| `fe32_soc/z` | 3 | 99.09 s | 18.23 s (14 it) | **5.44×** | `9.0e-08` | 23,711 MiB |

</details>

### 2. Noncollinear + Spin-Orbit Hybrid Functionals (`HSE06 + SOC`, `-np 1 --omp 1`)

In upstream QE 7.6, `noncolin = .true.` forces `exxinit` onto the host CPU and disables batched GPU pair-density evaluation. Quantum-VYVANSE implements a full GPU-resident spinor `exxinit` and batched spinor `vexx_fast_main_nc_{dp,sp}` kernel (supporting both time-reversal symmetric and ferromagnetic `domag = .true.` systems):

| Benchmark (`HSE06 + SOC`) | Upstream QE 7.6 Wall | Quantum-VYVANSE Wall (FP64 / `SP=1`) | Wall Speedup | PWSCF Speedup | `exxinit` (Up → VYV) | $\|\Delta E\|$ (Ry) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Si` ($4^3\ k, 2^3\ q$, 50 Ry) | 51.17 s | **4.36 s** / 4.41 s | **11.7×** | **14.7×** | 45.68 s → 0.15 s (305×) | `0.00e+00` |
| `Si` ($6^3\ k, 2^3\ q$, 50 Ry) | 243.52 s | **5.12 s** / 5.22 s | **47.6×** | **58.3×** | 231.12 s → 0.18 s (1,284×) | `0.00e+00` |
| `fcc-Au` $5d$ ($4^3\ k, 2^3\ q$, 60 Ry) | 222.07 s | 7.09 s / **7.04 s** | **31.3×** (31.5×) | **36.2×** | 210.12 s → 0.14 s (1,501×) | `0.00e+00` |
| Monolayer `MoS₂` ($6\times6\times1\ k$, 50 Ry) | >360.0 s (timeout) | 15.63 s / **14.97 s** | **>23.0×** (>24.1×) | **>24.6×** | → 0.36 s | Converged (`-182.96217041 Ry`) |
| Ferromagnetic `hcp-Co` (`domag`, $4\times4\times2\ k$) | >360.0 s (timeout) | 17.69 s / **17.45 s** | **>20.4×** (>20.6×) | **>21.5×** | → 0.86 s | Exact $M = [0, 0, 3.37]/4.08\,\mu_B$ |
| Ferromagnetic `hcp-Co` (`domag`, $2\times2\times1\ k, 1^3\ q$) | 14.41 s | **5.58 s** | **2.58×** | **2.89×** | 5.97 s → 0.14 s (43×) | `0.00e+00` (exact $M = 3.00/3.81\,\mu_B$) |

Receipt: [`results/vyvanse_nc_exx_soc.json`](./results/vyvanse_nc_exx_soc.json).

### 3. Collinear Hybrid Functionals (`HSE06`), Collinear PBE, & Phonon DFPT (`ph.x`, `-np 1 --omp 1`)

Built on Discovered Materials' `dm_qe` GPU `ph.x` and batched collinear `EXX` engines unified with Quantum-VYVANSE's core `pw.x` SCF accelerators:

| Benchmark | Upstream QE 7.6 Wall | Quantum-VYVANSE Wall | Wall Speedup | Internal `PWSCF`/`PH` Speedup | Notes / Parity |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Si` USPP `HSE06` ($6^3\ k, 2^3\ q$, 35 Ry) | 85.29 s | **4.30 s** | **19.9×** | **25.1×** | $\|\Delta E\| = 0.00\times10^0\text{ Ry}$ (`-21.23690794 Ry`) |
| `Si₈` USPP `HSE06` (8-at, $4^3\ k, 2^3\ q$, 35 Ry) | >600.0 s (EXX it 1) | **21.00 s** | **>28.6×** | **>30×** | Converged (`-85.02823879 Ry`) |
| `Si` NC `HSE06` ($10^3\ k, 2^3\ q$, 60 Ry) | 25.33 s | **5.87 s** | **4.31×** | **4.89×** | Matches `q-e@develop` to `0.00e+00 Ry`\* |
| Monolayer `MoS₂` `HSE06` ($6\times6\times1\ k, 2\times2\times1\ q$) | 15.23 s | **6.57 s** | **2.32×** | **2.53×** | Matches `q-e@develop` to `0.00e+00 Ry`\* |
| Collinear `Fe₁₆` PBE (`nspin=2`, $4^3\ k$, 80 Ry) | 39.41 s (27 it) | **14.49 s** (15 it) | **2.72×** | **2.83×** | Matches `q-e@develop` to `0.00e+00 Ry`\* |
| `Si` `ph.x` at $\Gamma$ (`epsil = .true.`) | 11.00 s | **3.34 s** | **3.29×** | **4.19×** (`PH`) | $\epsilon_\infty = 24.8327$, $\omega_{\text{TO}} = 519.31\text{ cm}^{-1}$ |
| `Si` `ph.x` at $q = (0.3, 0.2, 0.1)$ | 59.87 s | **4.91 s** | **12.2×** | **14.9×** (`PH`) | Max $|\Delta\omega| < 0.03\text{ cm}^{-1}$ across all 6 modes |

*\*Because the unified build branches from `dm_qe` (based on upstream `q-e@develop`), `Si` NC `HSE06`, collinear `MoS₂` `HSE06`, and collinear `Fe₁₆` inherit upstream `q-e@develop`'s updated `XClib`/`EXX` baseline energy and match unmodified `q-e@develop` to `0.00e+00 Ry`. Receipt: [`results/vyvanse_hybrids_and_ph.json`](./results/vyvanse_hybrids_and_ph.json).*

---

## New Magnetic-Materials Physics Features

Quantum-VYVANSE introduces three tightly integrated capabilities inside `pw.x` (plus one standalone companion Python CI solver) specifically designed for first-principles magnetocrystalline anisotropy and rare-earth permanent-magnet modeling.

### Feature 1: Smooth Variational Multicollinear PBE (`MC-PBE`) + Exact Dual-Jet Kernel

**Motivation.** Upstream Quantum ESPRESSO's noncollinear PBE functional projects gradients onto the local magnetization unit vector $\hat{\mathbf{m}}(\mathbf{r}) = \mathbf{m}(\mathbf{r})/|\mathbf{m}(\mathbf{r})|$, introducing a non-analytic cusp wherever $|\mathbf{m}(\mathbf{r})| \to 0$ (interstitial regions, nodal planes, non-magnetic atoms). While benign in many static total-energy runs, that cusp causes severe numerical instabilities in noncollinear linear response ($d\mathbf{V}_{\text{xc}}/d\mathbf{m}$).

**Implementation (`UtilXlib/qe_mc_pbe.cu`).** Quantum-VYVANSE adds a smooth, variationally consistent multicollinear PBE functional constructed by averaging collinear PBE over an isotropic spherical quadrature of $N_{\Omega}$ spin projection axes $\hat{\mathbf{u}}_q$ (`mc_xc_order`, default `12`):

$$E_{\text{xc}}^{\text{MC-PBE}}[n, \mathbf{m}] = \int d\mathbf{r}\, \sum_{q=1}^{N_\Omega} w_q\, \varepsilon_{\text{xc}}^{\text{PBE}}\!\left(n_q^+, n_q^-, |\nabla n_q^+|, |\nabla n_q^-|\right), \qquad n_q^\pm = \frac{1}{2}\!\left(n \pm \hat{\mathbf{u}}_q \cdot \mathbf{m}\right).$$

Because every quadrature term is smooth through $\mathbf{m} = \mathbf{0}$ and invariant under global spin rotations, the functional has an analytic, symmetric second derivative everywhere. `qe_mc_pbe.cu` evaluates both the potential $(v_0, \mathbf{B}_{\text{xc}})$ and the exact linear-response kernel $(dV_{\text{xc}}/dn, dV_{\text{xc}}/d\mathbf{m})$ on GPU via exact dual-jet differentiation, plugged directly into `PW/src/v_of_rho.f90` and `LR_Modules/dv_of_drho.f90`.

**Usage in `pw.x` (`&SYSTEM`):**
```fortran
&SYSTEM
  noncolin    = .true.
  lspinorb    = .true.
  mc_pbe      = .true.
  mc_xc_order = 12        ! spherical quadrature order (default: 12)
/
```

**H100 Verification ([`results/vyvanse_feature1_mcpbe.json`](./results/vyvanse_feature1_mcpbe.json)):**
- GPU vs. host reference parity: **`4.44 × 10⁻¹⁶`**
- Analytical Hessian symmetry relative error: **`4.41 × 10⁻¹⁵`**
- Finite-difference verification: gradient **`2.09 × 10⁻⁹`**, scalar/magnetic kernel **`1.57 × 10⁻⁹`** / **`1.27 × 10⁻¹¹`**, `n_clamped = 0`
- End-to-end `SO(3)` spin-rotation invariance on non-SOC `hcp-Co` (`0°` vs. `37°`): **`0.0000 μeV`** (`-612.06789233 Ry` identical to all printed digits)

---

### Feature 2: Single-Orientation Self-Consistent $K_1$ DFPT + Exact Atomic Site Decomposition

**Motivation.** Computing the uniaxial magnetocrystalline anisotropy constant $K_1$ by subtracting two total-energy SCF runs ($\Delta E = E[\mathbf{m}\parallel a] - E[\mathbf{m}\parallel c]$) requires resolving sub-meV differences out of $10^4\text{–}10^5\text{ eV}$ total energies, amplifies $k$-mesh and symmetry-breaking noise, doubles the required SCF work, and gives no direct way to decompose $K_1$ onto individual crystallographic sites.

**Implementation (`PW/src/qe_k1_dfpt.f90`).** Enabled via `l_k1_dfpt = .true.` (paired with `mc_pbe = .true.`), Quantum-VYVANSE runs **one** ground-state SCF calculation along the reference axis (e.g., $\hat{\mathbf{z}}$) and immediately performs a self-consistent spin-co-moving unitary rotation perturbation $U(\theta) = \exp(-i \frac{\theta}{2} \hat{\mathbf{n}}_{\text{rot}} \cdot \boldsymbol{\sigma})$.

1. In the co-moving frame, the perturbation enters strictly through the spin-orbit coupling commutator $H^{(1)}_{\text{SOC}}$ and $H^{(2)}_{\text{SOC}}$ on the nonlocal pseudopotential projectors, while a global transverse Lagrange multiplier $\boldsymbol{\lambda}^{(1)}\cdot\boldsymbol{\sigma}$ enforces zero net transverse moment drift ($\mathbf{M}_1^\perp = \mathbf{0}$).
2. Self-consistent charge/spin response is converged via a GPU-resident **Stoner–LDOS preconditioned FGMRES** outer loop wrapping a zero-sync device **Sternheimer CG** solver with conduction-subspace deflation.
3. At convergence, `pw.x` reports **three independent exact estimators** of $K_1$ — Hellmann–Feynman ($K_1^{\text{HF}}$), variational second-order ($K_1^{\text{Var}}$), and the Ward-identity torque form ($K_1^{\text{Ward}}$) — along with an **exact additive atomic site decomposition**:

$$K_1 = \sum_{I=1}^{N_{\text{at}}} K_{1,I}, \qquad K_{1,I} = K_{1,I}^{(2)} + K_{1,I}^{(1)},$$

where every atom's second-order bare SOC term and first-order response term sum identically to $K_1^{\text{HF}}$ to machine precision (`≤ 3×10⁻¹⁴ meV`).

**Usage in `pw.x` (`&SYSTEM`):**
```fortran
&SYSTEM
  noncolin       = .true.
  lspinorb       = .true.
  mc_pbe         = .true.
  l_k1_dfpt      = .true.
  k1_rot_axis(1) = 0.0, k1_rot_axis(2) = 1.0, k1_rot_axis(3) = 0.0
  k1_dfpt_tol    = 1.0d-7
  k1_dfpt_out    = 'k1_dfpt.json'
/
```

**H100 Verification ([`results/vyvanse_feature2_k1_core.json`](./results/vyvanse_feature2_k1_core.json), [`results/vyvanse_feature2_k1_prod.json`](./results/vyvanse_feature2_k1_prod.json)):**

| System | Total Wall (SCF + DFPT) | FGMRES Iters | $K_1^{\text{HF}}$ (meV) | $\|K_1^{\text{HF}} - K_1^{\text{Var}}\|$ | $\|K_1^{\text{HF}} - K_1^{\text{Ward}}\|$ | $\|\sum_I K_{1,I} - K_1^{\text{HF}}\|$ | $\|\mathbf{M}_1^\perp\|$ ($\mu_B$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hcp_co_12` | **30.15 s** (21.03 s DFPT)\* | 9 | `-0.009567` | `1.20e-11` | `6.90e-07` | `5.90e-15` | `1.63e-18` |
| `yco5_6` | **72.06 s** (54.86 s DFPT)\* | 12 | `+1.332247` | `9.56e-10` | `1.74e-05` | `0.00e+00` | `2.09e-15` |
| `yfe11ti_2` | **63.51 s** (51.21 s DFPT) | 20 | `-0.894662` | `4.51e-10` | `6.84e-05` | `2.95e-15` | `1.78e-12` |
| `yco5_10` | **187.22 s** (137.64 s DFPT) | 9 | `+1.441413` | `1.00e-09` | `2.28e-05` | `5.90e-15` | `7.32e-15` |
| `yfe11ti_4` | **212.26 s** (167.32 s DFPT) | 17 | `+0.127541` | `1.51e-11` | `9.16e-06` | `3.39e-14` | `8.24e-13` |

*\*Compared against upstream QE 7.6 GPU 2-direction SCF finite differences (`z` + `a90`), single-orientation $K_1$ DFPT is **4.61× faster** on `hcp_co_12` (`139.11 s → 30.15 s`) and **2.60× faster** on `yco5_6` (`187.50 s → 72.06 s`) while simultaneously delivering exact site attribution.*

**Example Exact Site Decomposition — $\text{YCo}_5$ (`yco5_10`, $K_1 = +1.441413\text{ meV/f.u.}$):**

| Wyckoff Site | Multiplicity | $K_{1,I}^{(2)}$ (meV/atom) | $K_{1,I}^{(1)}$ (meV/atom) | $K_{1,I}$ (meV/atom) | Site Subtotal (meV/f.u.) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `Y (1a)` | 1 | `+61.5523` | `-61.5117` | `+0.0406` | `+0.0406` |
| `Co (2c)` | 2 | `+28.9513` | `-28.6895` | `+0.2618` | `+0.5236` |
| `Co (3g)` | 3 | `+28.5467` / `+28.8939` | `-28.1841` / `-28.6366` | `+0.3627` (×1), `+0.2573` (×2) | `+0.8772` |
| **Sum** | **6 atoms** | | | **Residual vs. $K_1^{\text{HF}}$: `5.90e-15 meV`** | **`+1.4414` meV** |

---

### Feature 3: Spherical Open-Core $4f$ + Rank-14 Pauli Shift + 14-Orbital Multiplet CI

**Motivation.** Standard Kohn–Sham DFT and DFT+$U$ treat localized lanthanide $4f$ electrons as single Slater determinants of itinerant bands, producing artificial $4f$–$3d$ hybridization, uncontrolled self-interaction errors, and broken Russell–Saunders / $J$-mixing multiplet structure—failing to predict the strong uniaxial anisotropy of $\text{SmCo}_5$ or the spin-reorientation transition $T_{\text{SR}}$ of $\text{Nd}_2\text{Fe}_{14}\text{B}$.

**Implementation (`PW/src/qe_opencore_4f.f90` + `companion/qe_opencore_4f_ci.py`).**
1. **Inside `pw.x` (`opencore_4f = .true.`):** For each rare-earth species with `opencore_n4f(ityp) > 0`, Quantum-VYVANSE removes the $n_{4f}$ localized $4f$ electrons from the valence count, freezes their exact spherical atomic $4f$ radial density $\rho_{4f}^{\text{sph}}(r)$ into the Hartree + XC potential in `v_of_rho`, and injects a **rank-14 Pauli orthogonalization shift projector** directly inside `h_psi`:

$$\hat{V}_{\text{Pauli}} = \Delta \sum_{I \in \text{RE}} \sum_{m=-3}^{3} \sum_{\sigma \in \{\uparrow, \downarrow\}} |\phi_{4f, I m \sigma}\rangle \langle \phi_{4f, I m \sigma}|, \qquad \Delta = \text{opencore\_shift\_ry}\ (\text{default } 2.5\text{ Ry}).$$

This prevents valence $5d$/$6s$/$3d$ states from collapsing into the unpopulated $4f$ shell without distorting the crystal potential. At the end of SCF, `pw.x` exports the converged effective potential $V_{\text{eff}}(\mathbf{r})$ and spin-exchange field $\mathbf{B}_{\text{xc}}(\mathbf{r})$ to `opencore_export_dir`.
2. **Companion Multiplet CI (`companion/qe_opencore_4f_ci.py`):** Projects the exported fields onto each lanthanide site via exact **Fourier–Bessel** integrals to extract the Wybourne crystal-field parameters $B_k^q$ ($k = 2, 4, 6$) and the open-core $3d\text{–}4f$ exchange field $B_{\text{ex}}^{\text{OC}}$, then diagonalizes the **exact full 14-spin-orbital $4f^n$ multiplet CI Hamiltonian** (Slater–Condon Coulomb $F^2, F^4, F^6$ + spin-orbit $\zeta_{4f}$ + $B_k^q$ + $B_{\text{ex}}^{\text{OC}}(T)$) — `2,002` Slater determinants for $\text{Sm}^{3+}$ ($4f^5$) and `364` for $\text{Nd}^{3+}$ ($4f^3$) — across temperature $T$, combining with the DFT $3d$-sublattice $K_1^{(3d)}(T)$ to predict $K_1(T)$, $K_2(T)$, and spin-reorientation temperature $T_{\text{SR}}$.

**Usage in `pw.x` (`&SYSTEM`) + Companion CLI:**
```fortran
&SYSTEM
  noncolin            = .true.
  lspinorb            = .true.
  mc_pbe              = .true.
  opencore_4f         = .true.
  opencore_n4f(1)     = 5.0          ! Sm3+ (4f^5); use 3.0 for Nd3+ (4f^3)
  opencore_shift_ry   = 2.5          ! rank-14 Pauli orthogonalization shift (Ry)
  opencore_export_dir = './export'
/
```
```bash
python3 companion/qe_opencore_4f_ci.py \
  ./export/opencore_meta.json \
  --ion Sm3+ \
  --k1-3d-mev 1.50 \
  --out smco5_ci.json
```

**H100 Verification ([`results/vyvanse_feature3_smco5.json`](./results/vyvanse_feature3_smco5.json), [`results/vyvanse_feature3_nd2fe14b.json`](./results/vyvanse_feature3_nd2fe14b.json)):**
- **$\text{SmCo}_5$ Pauli Orthogonalization Ablation:** Turning on $\Delta = 2.5\text{ Ry}$ reduces spurious valence $4f$ leakage by **197×** (`0.5164 e` at $\Delta = 0$ → `0.0026 e` at $\Delta = 2.5\text{ Ry}$).
- **$\text{SmCo}_5$ ($\text{Sm}^{3+}$, 2,002-dim CI):** $B_{20} = -49.19\text{ meV}$, $B_{\text{ex}}^{\text{OC}} = 481.70\text{ T}$, **`300 K` $K_1 = +15.350\text{ meV/f.u.} = +28.59\text{ MJ/m}^3$** (total run including SCF + $K_1^{(3d)}$ DFPT + CI: `119.12 s`, `6,355 MiB` VRAM).
- **68-Atom $\text{Nd}_2\text{Fe}_{14}\text{B}$ ($\text{Nd}^{3+}$, 364-dim CI):** Converged in **30 SCF iterations** (`413.78 s`, `21,713 MiB` VRAM vs. 105 iterations with standard mixing); $\text{Nd}(4f)$ $B_{20} = +40.98\text{ meV}$, $B_{\text{ex}}^{\text{OC}} = 679.43\text{ T}$; $\text{Nd}(4g)$ $B_{20} = +77.99\text{ meV}$, $B_{\text{ex}}^{\text{OC}} = 729.42\text{ T}$; low-$T$ easy-cone canting $\theta_{\text{eq}}(10\text{ K}) = 25^\circ$; spin-reorientation transition **$T_{\text{SR}} = 124.9\text{ K}$** (exp. `135 K`); **`300 K` $K_1 = +7.818\text{ meV/f.u.} = +5.30\text{ MJ/m}^3$** (exp. `4.9 MJ/m³`).

---

## GPU Architecture & Runtime Switches

Quantum-VYVANSE combines two complementary acceleration layers:

1. **Core `pw.x` SCF + Noncollinear EXX + Magnetic DFPT Engine (Quantum-VYVANSE original):**
   - **1D phase-tiled separable nonlocal projectors** (`QE_GPU_TILED_VKB`): eliminates materializing the huge $O(N_{\text{pw}} N_{\text{kb}})$ `vkb` matrix on large supercells (`−234 MiB` net peak VRAM on `fe64_soc`) while fusing `calbec`/`add_vuspsi` into high-occupancy GPU tiles.
   - **Ozaki-II CRT INT8 Tensor Core FP64-emulated GEMMs** (`QE_GPU_OZAKI`): accelerates tall-skinny `cegterg` / subspace projection GEMMs on Hopper/Ampere Tensor Cores while retaining exact FP64 convergence.
   - **Adaptive Collinear-to-SOC & Coarse-$k$ Multigrid Continuation** (`QE_GPU_COL_PRED`, `QE_GPU_MG_SCF`): converges charge and collinear spin rapidly before lifting directly to exact fine-grid noncollinear+SOC polish to the user's exact `conv_thr`.
   - **Barat–Levitt–Torrent (2026) Stoner–LDOS GPU Charge/Spin Mixer** (`QE_GPU_STONER_MIX`, `QE_GPU_MIX`): accumulates the spin-projected LDOS inside `sum_band` with zero extra FFTs to precondition soft magnetic modes, cutting SCF iterations by 2–3× on hard magnetic cells (`fe64_soc` 45 → 15 iters, `yfe11ti_4` 48 → 20 iters, `Nd₂Fe₁₄B` 105 → 30 iters).
   - **Fused GPU Real-Space $V_{\text{NL}}$ Early Pass** (`QE_GPU_REALSPACE_VNL`), **Batched `vloc_psi` + Multi-Stream $k$-Point Concurrency** (`QE_GPU_KSTREAMS`), **Device-Resident `evc` Cache** (`QE_GPU_EVC_CACHE`), and **Mixed-Precision Early Davidson + Locking** (`QE_GPU_SAFE_MIXED`, `QE_GPU_DAV_LOCK`) — all automatically latching to exact FP64 reciprocal-space evaluation for the final polish iterations.
   - **Noncollinear+SOC GPU `EXX` (`PW/src/exx_bp.f90`):** Device-resident spinor `exxinit` and L2-blocked batched spinor `vexx_fast_main_nc_{dp,sp}` supporting `domag = .true.` and `QE_EXX_SP=0/1`.
2. **GPU `ph.x` DFPT & Collinear Hybrid `EXX` Engine (from Discovered Materials' `dm_qe`):**
   - Full device-resident phonon DFPT (`PHonon/PH/*_dev.f90`, `beta_cache.f90`), batched collinear GPU `exxinit` / `vexx_bp_k_gpu_fast` (with USPP/PAW EXX augmentation, forces, and stress), and small-subspace host-LAPACK fallback in `LAXlib/cdiaghg.f90`.

All Quantum-VYVANSE optimizations are enabled safely by default and individually toggleable via environment variables:

| Environment Variable | Default | Description |
| :--- | :---: | :--- |
| `QE_GPU_COL_PRED` | `1` | Collinear-to-SOC continuation predictor for low-$k$ magnetic supercells (`0` disables) |
| `QE_GPU_MG_SCF` | `1` | Coarse-$k$ multigrid SCF continuation (`0` disables) |
| `QE_GPU_STONER_MIX` | `1` | Barat–Levitt–Torrent Stoner–LDOS magnetic SCF preconditioner (`0` disables) |
| `QE_GPU_OZAKI` | `1` | Ozaki-II INT8 Tensor Core FP64-emulated tall-skinny GEMMs (`0` uses cuBLAS FP64) |
| `QE_GPU_TILED_VKB` | `1` | 1D phase-tiled separable nonlocal projectors (`0` uses standard `vkb`) |
| `QE_GPU_REALSPACE_VNL` | `1` | Early-SCF GPU real-space $V_{\text{NL}}$ pass with automatic exact reciprocal-space polish |
| `QE_GPU_SAFE_MIXED` | `1` | Early-SCF mixed-precision Davidson with automatic exact FP64 latch |
| `QE_GPU_KSTREAMS` | `auto` | Multi-stream $k$-point worker concurrency (`0` disables) |
| `QE_GPU_EVC_CACHE` | `1` | Device-resident `evc` cache across SCF iterations (auto-flushed on `disk_io` / `EXX`) |
| `QE_EXX_NC_FAST` | `1` | GPU-resident noncollinear+SOC `exxinit` & batched spinor `vexx` (`0` uses stock path) |
| `QE_EXX_FAST` | `1` | GPU-resident collinear batched `vexx` (`dm_qe` engine; `0` uses stock path) |
| `QE_EXX_SP` | `0` | Single-precision pair FFTs in `vexx` (`0` = exact FP64, `1` = SP pair FFTs) |
| `QE_GPU_K1_STONER` | `1` | Transverse Stoner–LDOS right preconditioner inside $K_1$ DFPT FGMRES |

---

## Building & Verifying

### Prerequisites
- Linux x86\_64 with an NVIDIA Ampere/Hopper/Blackwell GPU (`sm_80` / `sm_90` / `sm_100`)
- NVIDIA HPC SDK (`nvfortran`, `nvc++`, `nvcc`, `cuBLAS`, `cuSOLVER`, `cuFFT`, OpenMPI) — tested with NVHPC 25.5 / CUDA 12.9
- `git`, `m4`, `python3` with `numpy` and `scipy`

### One-Command Build

```bash
# Default unified build (dm_qe@459623780 + Quantum-VYVANSE: GPU pw.x, ph.x, NC/collinear EXX, Features 1–3)
./scripts/build_vyvanse.sh --prefix /opt/qe-vyvanse --cuda-cc 90

# Optional standalone build on pure upstream QE 7.6 (without dm_qe ph.x/collinear EXX)
./scripts/build_vyvanse.sh --qe76 --prefix /opt/qe-vyvanse-76 --cuda-cc 90
```

> **Runtime tip:** Always export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NO_STOP_MESSAGE=1` when running single-rank NVHPC GPU builds to avoid OpenBLAS host-thread contention.

### Running the Verification Suites

```bash
source scripts/qe_env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export QE_PW_BIN=/opt/qe-vyvanse/bin/pw.x

# 1. Noncollinear+SOC SCF parity & benchmark suite (9 cases vs. upstream oracle)
python3 benchmarks/qe_verifier.py \
  --pw "$QE_PW_BIN" --omp 1 --pseudo-dir ./pseudos --work-dir ./work/soc_core \
  --cases hcp_co_12,yco5_6,yfe11ti_2 --oracle results/upstream_oracle_core.json \
  --out results/run_soc_core.json
python3 benchmarks/qe_verifier.py \
  --pw "$QE_PW_BIN" --omp 1 --pseudo-dir ./pseudos --work-dir ./work/soc_large \
  --cases yco5_10,yfe11ti_4,fe32_soc,fe64_soc --oracle results/upstream_oracle_large.json \
  --out results/run_soc_large.json

# 2. Feature 1: MC-PBE CUDA unit tests, Hessian symmetry & SO(3) invariance
python3 benchmarks/verify_feature1_mcpbe.py

# 3. Feature 2: Single-orientation K1 DFPT (HF = Var = Ward = sum K1_I)
python3 benchmarks/bench_k1_dfpt.py \
  --tag core --pw "$QE_PW_BIN" --cases hcp_co_12,yco5_6,yfe11ti_2 \
  --work-root ./work/k1_core --out results/run_k1_core.json

# 4. Feature 3: Open-core 4f + Pauli ablation + 14-orbital CI (SmCo5 & Nd2Fe14B)
python3 benchmarks/verify_feature3_opencore_ci.py

# 5. Noncollinear+SOC HSE06+SOC hybrid benchmark suite
python3 benchmarks/bench_nc_exx_soc.py vyvanse results/run_nc_exx_soc.json
```

---

## Repository Structure

```text
Quantum-VYVANSE/
├── LICENSE                         # Verbatim GNU General Public License v2.0 (GPL-2.0-or-later)
├── THIRD_PARTY_NOTICES.md          # Complete attribution & provenance (QE, dm_qe, ONCVPSP/PseudoDojo)
├── README.md
├── patches/
│   ├── dm_qe_plus_wave6_unified.patch      # Unified patch for dm_qe@459623780 (recommended)
│   ├── qe76_gpu_accel_and_features.patch   # Standalone patch for unmodified upstream QE 7.6
│   ├── qe_gpu_accel.cu                     # Core CUDA acceleration kernels
│   ├── qe_mc_pbe.cu                        # Smooth MC-PBE & exact dual-jet linear-response kernel
│   ├── qe_gpu_accel_mod.f90                # Runtime flags, pools & continuation controller
│   ├── qe_gpu_wrappers.f90                 # ISO C/CUDA wrappers & Davidson/subspace hooks
│   ├── qe_k1_dfpt.f90                      # Single-orientation self-consistent K1 DFPT driver
│   ├── qe_opencore_4f.f90                  # Spherical 4f open-core & rank-14 Pauli shift
│   └── apply_{nc_exx_gpu,qe_accel,qe_features}.py
├── companion/
│   └── qe_opencore_4f_ci.py                # Fourier-Bessel B_k^q / B_ex extractor & 4f^n multiplet CI
├── scripts/
│   ├── build_vyvanse.sh                    # One-command reproducible GPU build script
│   ├── qe_env.sh                           # NVHPC / CUDA environment helper
│   ├── bootstrap_qe.sh                     # Unmodified upstream QE 7.6 GPU oracle builder
│   ├── psml_to_upf.py                      # PSML -> UPF v2 converter
│   └── run_baseline_profile.sh             # Nsight Systems profiling helper
├── benchmarks/                             # Automated verifiers & microbenchmarks
├── pseudos/                                # Fully relativistic ONCVPSP / PseudoDojo UPF tables
└── results/                                # Curated idle-H100 JSON benchmark & parity receipts
```

---

## Credits, Citations & License

Quantum-VYVANSE is released under the **GNU General Public License v2.0 or later (`GPL-2.0-or-later`)** — see [`LICENSE`](./LICENSE) and [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for complete copyright, license, and provenance notices.

- **Quantum ESPRESSO** (<https://www.quantum-espresso.org>, `GPL-2.0-or-later`): Copyright (C) Quantum ESPRESSO Foundation and contributors. Please cite:
  - P. Giannozzi *et al.*, *J. Phys.: Condens. Matter* **21**, 395502 (2009).
  - P. Giannozzi *et al.*, *J. Phys.: Condens. Matter* **29**, 465901 (2017).
  - P. Giannozzi *et al.*, *J. Chem. Phys.* **152**, 154105 (2020).
- **Discovered Materials — `dm_qe`** (<https://github.com/discovered-materials/dm_qe>, commit `459623780`, [technical blog](https://discoveredmaterials.com/research/accelerating-quantum-espresso/), `GPL-2.0-or-later`): Copyright (C) Discovered Materials and Quantum ESPRESSO contributors. Quantum-VYVANSE's unified build directly builds upon `dm_qe`'s GPU-resident `ph.x` DFPT engine, batched collinear hybrid `EXX` engine (`exx_bp.f90`), and small-$n$ host-LAPACK `cdiaghg` fallback, and extends its `exx_bp.f90` architecture to full noncollinear + spin-orbit coupling (`noncolin`, `lspinorb`, `domag`).
- **Pseudopotentials (`pseudos/*.upf`):** ONCVPSP (D. R. Hamann, *Phys. Rev. B* **88**, 085117 (2013)) and PseudoDojo (M. J. van Setten *et al.*, *Comput. Phys. Commun.* **226**, 39 (2018)).
- **Algorithmic references:** Barat–Levitt–Torrent (2026) Stoner–LDOS magnetic SCF preconditioning (`arXiv:2606.26693`); Ozaki-II CRT INT8 Tensor Core FP64-emulated GEMMs; smooth multicollinear XC functionals (Scalmani & Frisch, *J. Chem. Theory Comput.* **8**, 2193 (2012); Bulik *et al.*, *Phys. Rev. B* **87**, 035117 (2013)).
