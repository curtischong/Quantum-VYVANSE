# Third-Party Notices & License Attribution

**Quantum-VYVANSE** is distributed under the **GNU General Public License v2.0 or later (`GPL-2.0-or-later`)**. A verbatim copy of the GNU General Public License version 2 is included in [`LICENSE`](./LICENSE).

Because Quantum-VYVANSE consists of patches, CUDA/Fortran modules, and companion workflows built directly on top of **Quantum ESPRESSO** and **Discovered Materials' `dm_qe`** fork, all derivative patches and modified Quantum ESPRESSO source integrations in this repository are released under `GPL-2.0-or-later` in full compliance with their licenses.

---

## 1. Quantum ESPRESSO

- **Project:** Quantum ESPRESSO (`q-e`)
- **Upstream Repository:** <https://gitlab.com/QEF/q-e>
- **Website:** <https://www.quantum-espresso.org>
- **License:** GNU General Public License, version 2 or later (`GPL-2.0-or-later`)
- **Copyright:** Copyright (C) Quantum ESPRESSO Foundation and contributors
- **Reference Baseline Used for Benchmarks:** Unmodified upstream `qe-7.6` (commit `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`), compiled with NVIDIA HPC SDK 25.5 / CUDA 12.9 (`--with-cuda-cc=90`).

### Required Scientific Citations for Quantum ESPRESSO

If you publish results computed with Quantum-VYVANSE, please cite the core Quantum ESPRESSO papers:

1. P. Giannozzi *et al.*, "QUANTUM ESPRESSO: a modular and open-source software project for quantum simulations of materials," *J. Phys.: Condens. Matter* **21**, 395502 (2009).
2. P. Giannozzi *et al.*, "Advanced capabilities for materials modelling with Quantum ESPRESSO," *J. Phys.: Condens. Matter* **29**, 465901 (2017).
3. P. Giannozzi *et al.*, "Quantum ESPRESSO toward the exascale," *J. Chem. Phys.* **152**, 154105 (2020).

---

## 2. Discovered Materials — `dm_qe`

- **Project:** `dm_qe` (Discovered Materials GPU-Accelerated Quantum ESPRESSO)
- **Repository:** <https://github.com/discovered-materials/dm_qe>
- **Base Commit Used in Unified Build:** `459623780` (branched from upstream Quantum ESPRESSO `develop`)
- **Technical Write-Up:** <https://discoveredmaterials.com/research/accelerating-quantum-espresso/>
- **License:** GNU General Public License, version 2 or later (`GPL-2.0-or-later`)
- **Copyright:** Copyright (C) Discovered Materials and Quantum ESPRESSO contributors

### Components Originating from `dm_qe`

Quantum-VYVANSE's unified build (`patches/dm_qe_plus_wave6_unified.patch`, built by `scripts/build_vyvanse.sh`) builds directly on top of `dm_qe@459623780` and preserves and integrates Discovered Materials' GPU optimizations:

1. **GPU-Resident Phonon DFPT Engine (`PHonon/PH/`):**
   - Device-resident DFPT and Sternheimer solver infrastructure (`dfpt_dev.f90`, `nscf_dev.f90`, `usaug_dev.f90`, `dvbare_dev.f90`, `dyn_dev.f90`, `phq_setup_dev.f90`, `beta_cache.f90`), providing the `ph.x` speedups at both Γ and finite q-points.
2. **Batched Collinear Hybrid Functional (`EXX`) Engine (`PW/src/exx_bp.f90`):**
   - Device-resident `exxinit` orbital buffer population, L2-blocked batched `vexx_bp_k_gpu_fast` pair-density exchange evaluation, device-cached Coulomb kernels, optional single-precision pair-FFT mode (`QE_EXX_SP`), and GPU-resident ultrasoft/PAW EXX augmentation, forces, and stress.
   - Quantum-VYVANSE extends this `dm_qe` foundation in `PW/src/exx_bp.f90` with full **noncollinear + spin-orbit coupling (`noncolin = .true.`, `lspinorb = .true.`, `domag = .true.`)** GPU `exxinit` and batched spinor `vexx_fast_main_nc_{dp,sp}` support.
3. **Small-Subspace Host-LAPACK Fallback (`LAXlib/cdiaghg.f90`):**
   - Host LAPACK fallback for tiny subspace eigenvalue problems (n ≤ 64) where cuSOLVER launch overhead dominates.

We gratefully acknowledge the Discovered Materials team for publishing `dm_qe` openly under `GPL-2.0-or-later`, making this unified build possible.

---

## 3. Quantum-VYVANSE Original Additions

All original CUDA kernels, Fortran modules, patch scripts, verification harnesses, and companion Python solvers authored for Quantum-VYVANSE are released under `GPL-2.0-or-later`:

- `patches/qe_gpu_accel.cu` — Custom CUDA kernels (1D phase-tiled separable Kleinman–Bylander projectors, batched/SRAM-tiled `vloc_psi`, Ozaki-II CRT INT8 Tensor Core FP64-emulated GEMMs, Stoner–LDOS GPU charge/spin mixer, real-space nonlocal projector pass, multi-stream k-point orchestrator).
- `patches/qe_mc_pbe.cu` — Smooth variational multicollinear PBE (`MC-PBE`) functional and exact dual-jet linear-response kernel.
- `patches/qe_gpu_accel_mod.f90`, `patches/qe_gpu_wrappers.f90` — Runtime configuration, device memory pools, collinear/multigrid continuation SCF controller, mixed-precision Davidson locking, and ISO C bindings.
- `patches/qe_k1_dfpt.f90` — Single-orientation self-consistent magnetic anisotropy (K<sub>1</sub>) DFPT driver with FGMRES, Stoner–LDOS preconditioning, and exact atomic site decomposition.
- `patches/qe_opencore_4f.f90` and `companion/qe_opencore_4f_ci.py` — Spherical 4f open-core density injection, rank-14 Pauli orthogonalization projector, Fourier–Bessel B<sub>k</sub><sup>q</sup> / B<sub>ex</sub><sup>OC</sup> extraction, and exact 14-spin-orbital 4f<sup>n</sup> multiplet CI solver.
- `patches/apply_nc_exx_gpu.py`, `patches/apply_qe_accel.py`, `patches/apply_qe_features.py` — Reproducible source patchers (including the noncollinear+SOC GPU `exxinit` and batched spinor `vexx` extension).
- `patches/dm_qe_plus_wave6_unified.patch` and `patches/qe76_gpu_accel_and_features.patch` — Unified (`dm_qe` + Quantum-VYVANSE) and standalone (`qe-7.6` + Quantum-VYVANSE) diff bundles.

---

## 4. Pseudopotentials (`pseudos/*.upf`)

The norm-conserving fully relativistic (`FR`) pseudopotentials bundled in `pseudos/` for benchmark and physics verification reproducibility are derived from open-source **ONCVPSP** / **PseudoDojo** scalar- and fully-relativistic PBE tables:

- D. R. Hamann, "Optimized norm-conserving Vanderbilt pseudopotentials," *Phys. Rev. B* **88**, 085117 (2013) (ONCVPSP, GPL).
- M. J. van Setten *et al.*, "The PseudoDojo: Training and grading a 85 element optimized norm-conserving pseudopotential table," *Comput. Phys. Commun.* **226**, 39–54 (2018) (PseudoDojo, GPL / CC-BY-4.0).
- `Sm.upf`, `Nd.upf`, and `Co_from_psml.upf` were converted from PseudoDojo `.psml` files into UPF v2 format using `scripts/psml_to_upf.py`.

---

## 5. Algorithmic References

- **Stoner–LDOS magnetic SCF preconditioning:** Barat, Levitt, and Torrent, *arXiv:2606.26693* (2026).
- **Ozaki-II INT8 CRT FP64-emulated GEMMs:** K. Ozaki, T. Ogita, S. Oishi, and S. M. Rump, *Numer. Algorithms* **59**, 95–117 (2012) and modern Chinese Remainder Theorem INT8 Tensor Core formulations.
- **Smooth multicollinear XC functionals:** G. Scalmani and M. J. Frisch, *J. Chem. Theory Comput.* **8**, 2193 (2012); I. W. Bulik, G. Scalmani, M. J. Frisch, and G. E. Scuseria, *Phys. Rev. B* **87**, 035117 (2013).
