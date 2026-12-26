"""True TorchSim-style Tensor-Batched Kohn-Sham DFT Engine (Single-GPU & Multi-GPU Pool).

Unlike process-level parallelism (MPS + multiple pw.x processes), this module drives
`libvyvanse_batched.so` — a native CUDA C++ Kohn-Sham SCF solver with an explicit
batch dimension `B` across the entire GPU stack inside ONE CUDA context per GPU:

  - Wavefunctions:      evc[B, nks, nbnd, npol, npwx]
  - Densities/Potentials: rho[B, nspin, nnr], veff[B, nspin, nnr], vltot[B, nnr]
  - Nonlocal projectors: vkb[C, nkb, npwx] built on-GPU from compact vkb_sp + tau[B]
  - Batched H|psi>:     quantized cufftPlanMany 3D FFTs + cublasZgemmStridedBatched
  - Batched Davidson:   compact m_max subspace + swap-to-back eviction of converged (b,k)
  - Batched V_Hxc:      exact QE Hartree + LDA/PBE/PBEsol + NLCC + noncolin lsign/ux
  - Batched Mixing:     Kerker-preconditioned Broyden + InFlight hot-swapping on axis B

Public classes:
  - TensorBatchedDFT:    Single-GPU batched-B engine (ONE CUDA context, ZERO MPS)
  - MultiGPUTensorPool:  Multi-GPU pool of 1 TensorBatchedDFT per GPU (e.g. 4x H200)
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO, Sequence

from vyvanse_sim.gpu import GPUTelemetryMonitor, discover_gpus
from vyvanse_sim.qe_env import build_qe_env, discover_nvhpc_env, rewrite_qe_paths
from vyvanse_sim.types import (
    BatchSummary,
    DFTResult,
    DFTSystem,
    GPUDevice,
)

RY_TO_EV = 13.605693122994
FORCES_VYV_VERSION = 4  # first state-file version that carries the atomic-charge table

# Functionals the CUDA XC kernels implement, as QE (iexch, icorr, igcx, igcc) ids
SUPPORTED_XC = frozenset({
    (1, 4, 0, 0),   # LDA (Slater + PW92)
    (1, 4, 3, 4),   # PBE
    (1, 4, 10, 8),  # PBEsol
    (1, 4, 12, 4),  # HSE06
    (6, 4, 8, 4),   # PBE0
    (5, 0, 0, 0),   # Hartree-Fock
})

# pw.x inputs that QE never resets between decks, so a warm process carries them into the next one
_STICKY_INPUTS = re.compile(
    r"\b(nqx[123]|exxdiv_treatment|x_gamma_extrapolation|yukawa|ecutvcut|exx_fraction|screening_parameter"
    r"|ref_alat|sic(?:_\w+)?|sci_[vc]b|pol_type|force_pairing|orbital_resolved|hubbard_v|mc_pbe|mc_xc_order"
    r"|l_k1_dfpt|k1_\w+|opencore_\w+|tefield2?|vdw_table_name|tqr|tq_smoothing|tbeta_smoothing"
    r"|startingpot|startingwfc|real_space)\s*(?:\([^)]*\)\s*)?=",
    re.IGNORECASE,
)

_LIB_LOCK = threading.Lock()
_CACHED_LIB: ctypes.CDLL | None = None


def _load_batched_lib() -> ctypes.CDLL:
    """Load libvyvanse_batched.so, preloading NVHPC libnvJitLink if needed."""
    global _CACHED_LIB
    with _LIB_LOCK:
        if _CACHED_LIB is not None:
            return _CACHED_LIB

        so_path = Path(__file__).resolve().parent / "libvyvanse_batched.so"
        if not so_path.is_file():
            raise FileNotFoundError(
                f"Compiled batched CUDA library not found at {so_path}. "
                "Build it with scripts/build_tensor_batcher.sh."
            )

        # Preload transitive CUDA/NVHPC shared libs (e.g., libnvJitLink.so.12 for cusparse/cusolver)
        # so Python callers work cleanly even without manually sourcing scripts/qe_env.sh.
        nvhpc_env = discover_nvhpc_env()
        cudas = []
        if "CUDADIR" in nvhpc_env:
            cudas.append(Path(nvhpc_env["CUDADIR"]) / "lib64")
        if "NVHPC" in nvhpc_env:
            cudas.append(Path(nvhpc_env["NVHPC"]) / "math_libs" / "lib64")
        for lib_dir in cudas:
            for name in ("libnvJitLink.so.12", "libcusparse.so.12"):
                cand = lib_dir / name
                if cand.is_file():
                    try:
                        ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass

        lib = ctypes.CDLL(str(so_path))

        lib.vyvanse_batch_create.argtypes = [ctypes.c_int]
        lib.vyvanse_batch_create.restype = ctypes.c_void_p

        lib.vyvanse_batch_destroy.argtypes = [ctypes.c_void_p]
        lib.vyvanse_batch_destroy.restype = None

        lib.vyvanse_batch_run_files.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.vyvanse_batch_run_files.restype = ctypes.c_int

        lib.vyvanse_batch_run_perturbed.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.vyvanse_batch_run_perturbed.restype = ctypes.c_int

        lib.vyvanse_batch_run_phonon_dfpt.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.vyvanse_batch_run_phonon_dfpt.restype = ctypes.c_int

        _CACHED_LIB = lib
        return lib


@dataclass(frozen=True)
class VYV1Header:
    """Compact metadata parsed from the 488-byte VYV1 binary state header."""

    nr1: int
    nr2: int
    nr3: int
    nnr: int
    nr1s: int
    nr2s: int
    nr3s: int
    nnr_s: int
    ngm: int
    ngms: int
    gstart: int
    ngl: int
    nat: int
    nsp: int
    nspin: int
    npol: int
    domag: int
    noncolin: int
    lspinorb: int
    okvan: int
    gamma_only: int
    doublegrid: int
    nks: int
    npwx: int
    nbnd: int
    nkb: int
    nhm: int
    lgauss: int
    ngauss: int
    niter: int
    nmix: int
    nsym: int
    iexch: int
    icorr: int
    igcx: int
    igcc: int
    is_hybrid: int
    colin_mag: int
    lsign: int
    alat: float
    omega: float
    nelec: float
    conv_thr: float
    ecutwfc: float
    ecutrho: float
    at: tuple[float, ...]
    ityp: tuple[int, ...]
    nh: tuple[int, ...] = ()
    exx_digest: str = ""
    version: int = FORCES_VYV_VERSION

    @property
    def xc_ids(self) -> tuple[int, int, int, int]:
        return (self.iexch, self.icorr, self.igcx, self.igcc)

    @property
    def is_supported(self) -> bool:
        """Whether this exported state can run in the native batched-B GPU SCF solver."""
        return not self.unsupported_reason

    @property
    def forces_unsupported_reason(self) -> str:
        if self.okvan and (self.noncolin or self.is_hybrid):
            return "forces are not implemented for ultrasoft noncollinear or hybrid runs"
        if self.version < FORCES_VYV_VERSION:
            return (
                f"forces need a VYV{FORCES_VYV_VERSION} state file but pw.x wrote VYV{self.version}: "
                "rebuild pw.x with scripts/build_vyvanse.sh and clear the export cache"
            )
        return ""

    @property
    def unsupported_reason(self) -> str:
        reasons: list[str] = []
        if self.gamma_only != 0:
            reasons.append("gamma_only")
        if self.xc_ids not in SUPPORTED_XC:
            reasons.append("XC(iexch={},icorr={},igcx={},igcc={})".format(*self.xc_ids))
        if self.okvan and self.noncolin and (self.lspinorb or self.is_hybrid):
            reasons.append("ultrasoft noncollinear with spin-orbit or a hybrid functional")
        return ", ".join(reasons)

    @property
    def fft_box(self) -> tuple[int, ...]:
        """Dense then smooth FFT dimensions."""
        return (self.nr1, self.nr2, self.nr3, self.nr1s, self.nr2s, self.nr3s)

    @property
    def bucket_key(self) -> tuple[object, ...]:
        """Compatibility key, FFT box aside, for packing distinct systems onto the same B axis.

        The engine pads the lattice-dependent extents (ngm, npwx, nks) to the bucket maximum and
        keeps per-slot G tables, so strained cells share a batch. Hybrid EXX still shares its settings
        (mixing fraction, screening) and q-grid tables across B, so it needs identical lattices and an
        identical exported EXX section. FFT boxes are matched by `make_buckets`.
        """
        lattice_key = (
            self.ngm, self.nks, self.npwx, self.nsym,
            round(self.alat, 6),
            tuple(round(x, 6) for x in self.at),
        ) if self.is_hybrid else ()
        return (
            self.nat, self.nsp,
            self.nspin, self.npol, self.domag, self.noncolin, self.lspinorb, self.colin_mag,
            self.okvan, self.doublegrid, self.is_hybrid,
            self.nbnd, self.nkb, self.nhm,
            self.xc_ids,
            self.ityp, self.nh,
            lattice_key, self.exx_digest,
        )

    def estimate_per_slot_bytes(self, *, shared_lattice: bool = True) -> int:
        """Estimate persistent GPU VRAM bytes per active slot b in the B tensor.

        With `shared_lattice=False` each slot also holds its own G tables and compact projectors.
        """
        kdim = self.npol * self.npwx
        evc_bytes = self.nks * self.nbnd * kdim * 16
        grid_bytes = (
            self.nnr * 8 * (2 + 5 * self.nspin)
            + self.ngm * 16 * (1 + (3 + 2 * min(8, max(1, self.nmix))) * self.nspin)
        )
        sym_bytes = max(1, self.nsym) * self.ngm * 20
        deeq_bytes = self.nat * self.nhm * self.nhm * (64 if self.noncolin else 8 * self.nspin)
        # FFT working buffers for v_of_rho scale with B * nspin * nnr
        fft_b_bytes = self.nnr * 16 * (1 + (6 if self.igcx else 1) * max(1, self.nspin if self.nspin <= 2 else 2))
        if shared_lattice:
            return evc_bytes + grid_bytes + sym_bytes + deeq_bytes + fft_b_bytes
        nh_tri = self.nhm * (self.nhm + 1) // 2 if self.okvan else 0
        lattice_bytes = (
            self.ngm * (40 + 16 * self.nsp * nh_tri)
            + self.nks * self.npwx * 16 * (1 + self.nsp * self.nhm)
        )
        return evc_bytes + grid_bytes + sym_bytes + deeq_bytes + fft_b_bytes + lattice_bytes


def _common_box(boxes: Sequence[tuple[int, ...]]) -> tuple[int, ...]:
    return tuple(max(dims) for dims in zip(*boxes))


def padded_header(headers: Sequence[VYV1Header]) -> VYV1Header:
    """Header with the common FFT box and padded extents the engine allocates for a bucket."""
    box = _common_box([h.fft_box for h in headers])
    return replace(
        headers[0],
        nr1=box[0], nr2=box[1], nr3=box[2], nnr=math.prod(box[:3]),
        nr1s=box[3], nr2s=box[4], nr3s=box[5], nnr_s=math.prod(box[3:]),
        ngm=max(h.ngm for h in headers),
        ngms=max(h.ngms for h in headers),
        npwx=max(h.npwx for h in headers),
        nks=max(h.nks for h in headers),
        nsym=max(h.nsym for h in headers),
        version=min(h.version for h in headers),
    )


def _bucket_key(system: DFTSystem, header: VYV1Header) -> tuple[object, ...]:
    """Header shape key, plus the pseudopotentials for USPP (whose species tables are shared across B)."""
    pseudos = tuple(re.findall(r"\S+\.(?:upf|van|rrkj3)\b", system.input_text, re.IGNORECASE)) if header.okvan else ()
    return header.bucket_key + (pseudos, str(system.pseudo_dir) if pseudos else "")


# A cell may move to a common FFT box holding up to this many times its own grid points (1.0: never)
MAX_FFT_GROWTH = 1.5
# FFT boxes with at least this many cells already batch well, so those cells never move to a larger box
FULL_BOX_CELLS = 16


@dataclass(frozen=True)
class ExportedSystem:
    index: int
    system: DFTSystem
    vyv_path: Path
    header: VYV1Header


@dataclass(frozen=True)
class SystemBucket:
    """Systems solved on one B axis; `header` carries their common FFT box and padded extents."""

    header: VYV1Header
    entries: tuple[ExportedSystem, ...]


def make_buckets(entries: Sequence[ExportedSystem], max_fft_growth: float) -> list[SystemBucket]:
    """Group compatible systems, moving cells with nearby FFT boxes onto one common box.

    A cell joins a larger box only while its dense and smooth grids each grow by at most
    `max_fft_growth` in points, and only if fewer than `FULL_BOX_CELLS` share its own box. Decks
    that set `nr1` etc. and hybrids always keep their own box.
    """
    by_key: dict[tuple[object, ...], dict[tuple[int, ...], list[ExportedSystem]]] = {}
    for e in entries:
        fixed = bool(e.header.is_hybrid or re.search(r"\bnr[123]s?\s*=", e.system.input_text, re.IGNORECASE))
        key = _bucket_key(e.system, e.header) + ((e.header.fft_box,) if fixed else ())
        by_key.setdefault(key, {}).setdefault(e.header.fft_box, []).append(e)

    buckets: list[SystemBucket] = []
    for by_box in by_key.values():

        def fits(boxes: Sequence[tuple[int, ...]]) -> bool:
            target = _common_box(boxes)
            return all(
                math.prod(target[g]) <= (max_fft_growth if len(by_box[box]) < FULL_BOX_CELLS else 1.0) * math.prod(box[g])
                for box in boxes for g in (slice(0, 3), slice(3, 6))
            )

        groups: list[list[tuple[int, ...]]] = []
        for box in sorted(by_box, key=lambda b: (math.prod(b), b), reverse=True):
            group = next((g for g in groups if fits([*g, box])), None)
            if group is None:
                groups.append([box])
            else:
                group.append(box)
        for group in groups:
            members = tuple(e for box in group for e in by_box[box])
            buckets.append(SystemBucket(padded_header([e.header for e in members]), members))
    return buckets


def shard_buckets(buckets: Sequence[SystemBucket], n_gpus: int) -> list[SystemBucket]:
    """Split buckets of at least `n_gpus` systems evenly across GPUs, largest shards first.

    GPUs pull shards from this list as they become free.
    """
    shards = [
        replace(b, entries=b.entries[g::n])
        for b in buckets
        for n in [n_gpus if len(b.entries) >= n_gpus else 1]
        for g in range(n)
    ]
    return sorted(
        shards,
        key=lambda b: (b.header.is_hybrid, len(b.entries) * b.header.estimate_per_slot_bytes()),
        reverse=True,
    )


def _read_exx_digest(f: BinaryIO, h: VYV1Header) -> str:
    """Hash the EXX section (settings, q-grid and symmetry tables) that a hybrid batch shares across B.

    Offsets follow the write order of patches/qe_batch_export.f90.
    """
    nhm2, spinor = h.nhm * h.nhm, h.npol * h.npwx
    f.seek(
        48 * 4 + 36 * 8
        + h.nat * (4 + 4 + 24) + h.nsp * (4 + 8 + 4) + 16 * h.ngl * h.nsp
        + h.ngm * (4 + 24 + 8 + 12) + h.nks * (4 + 4 + 24 + 8) + 4 * h.npwx * h.nks
        + 16 * h.nnr + 16 * h.ngm + h.nspin * (8 * h.nnr + 16 * h.ngm + 8 * h.nnr_s)
        + h.nat * nhm2 * (64 if h.noncolin else 8 * h.nspin)
        + (16 * h.npwx * h.nhm * h.nsp * h.nks if h.nkb else 0)
        + 16 * spinor * h.nbnd * h.nks
        + (h.nsym * (36 + 4 + 24 + 4 + 4) if h.nsym > 1 else 0)
    )
    if h.okvan:
        lmaxq, _, nlx, nqxq, nb_tri, nh_tri, mx_lpl, ap_n1 = struct.unpack("<8i", f.read(32))
        f.seek(
            8 + h.nsp * (4 + nhm2 * (16 + (128 if h.lspinorb else 0)) + 12 * h.nhm)
            + nlx * nlx * (4 + 4 * mx_lpl + 8 * ap_n1)
            + h.nsp * (8 * nqxq * nb_tri * lmaxq + 16 * h.ngm * nh_tri),
            os.SEEK_CUR,
        )
    settings = f.read(8 * 4 + 8 * 8)
    nq1, nq2, nq3, nqs, nkqs = struct.unpack("<5i", settings[:20])
    if nqs < 1 or nqs != nq1 * nq2 * nq3:
        raise ValueError(f"EXX section not found in {f.name}: q-grid {nq1}x{nq2}x{nq3} but nqs={nqs}")
    tables = f.read(
        nkqs * (24 + 4 + 4) + 4 * h.nks * nqs + 4 * h.nnr * h.nsym
        + (64 * h.nsym if h.noncolin else 0)
        + (h.nsym * (4 * h.nat + 8 * (9 + 25 + 49)) if h.okvan else 0)
    )
    return hashlib.sha256(settings + tables).hexdigest()


def read_vyv1_header(vyv_path: str | Path) -> VYV1Header:
    """Read metadata header (and, for hybrids, the EXX digest) from a VYV1 binary state file."""
    p = Path(vyv_path)
    with p.open("rb") as f:
        hi = struct.unpack("<48i", f.read(48 * 4))
        if hi[0] != 0x56595631:
            raise ValueError(f"Invalid VYV1 magic 0x{hi[0] & 0xffffffff:08x} in {p}")
        if hi[1] not in (1, 2, 3, 4):
            raise ValueError(f"Unsupported VYV version {hi[1]} in {p}")
        hd = struct.unpack("<36d", f.read(36 * 8))
        nat = hi[20]
        ityp = struct.unpack(f"<{nat}i", f.read(nat * 4))
        nh = struct.unpack(f"<{hi[21]}i", f.read(hi[21] * 4))
        header = VYV1Header(
            nr1=hi[2], nr2=hi[3], nr3=hi[4], nnr=hi[8],
            nr1s=hi[9], nr2s=hi[10], nr3s=hi[11], nnr_s=hi[15],
            ngm=hi[16], ngms=hi[17], gstart=hi[18], ngl=hi[19],
            nat=hi[20], nsp=hi[21], nspin=hi[22], npol=hi[23],
            domag=hi[24], noncolin=hi[25], lspinorb=hi[26], okvan=hi[27],
            gamma_only=hi[28], doublegrid=hi[29],
            nks=hi[30], npwx=hi[31], nbnd=hi[32], nkb=hi[33], nhm=hi[34],
            lgauss=hi[35], ngauss=hi[36], niter=hi[37], nmix=hi[38],
            nsym=hi[39], iexch=hi[40], icorr=hi[41], igcx=hi[42], igcc=hi[43],
            is_hybrid=hi[44], colin_mag=hi[45], lsign=hi[46],
            alat=hd[0], omega=hd[1], nelec=hd[4], conv_thr=hd[6],
            ecutwfc=hd[9], ecutrho=hd[10],
            at=tuple(hd[12:21]),
            ityp=tuple(ityp),
            nh=nh,
            version=hi[1],
        )
        return replace(header, exx_digest=_read_exx_digest(f, header)) if header.is_hybrid else header


def read_vyv1_tau(vyv_path: str | Path, header: VYV1Header) -> list[float]:
    """Atomic positions [nat * 3] (cartesian, alat units) stored in a VYV1 binary state file."""
    offset = 48 * 4 + 36 * 8 + 4 * header.nat + 4 * header.nsp + 4 * header.nat + 8 * header.nsp
    with Path(vyv_path).open("rb") as f:
        f.seek(offset)
        return list(struct.unpack(f"<{3 * header.nat}d", f.read(24 * header.nat)))


def choose_batch_width(
    header: VYV1Header,
    n_total: int,
    *,
    gpu_total_vram_mb: int = 143771,
    max_vram_fraction: float = 0.72,
    max_b: int = 128,
    shared_lattice: bool = True,
) -> int:
    """Automatically choose optimal batch width B on 1 GPU from tensor footprint & VRAM.

    Leaves headroom for the 8 GiB Davidson scratch pool + cuFFT plans + CUDA runtime (~4 GiB).
    """
    if n_total <= 1:
        return 1
    usable_bytes = int(gpu_total_vram_mb * 1024 * 1024 * max_vram_fraction) - 13 * 1024**3
    usable_bytes = max(usable_bytes, 4 * 1024**3)
    per_slot = max(header.estimate_per_slot_bytes(shared_lattice=shared_lattice), 1)
    fit_b = max(1, usable_bytes // per_slot)
    # Power-of-2 friendly cap up to max_b for cuFFT plan efficiency
    target = min(n_total, max_b, fit_b)
    return max(1, int(target))


def _parse_ph_input(input_text: str) -> tuple[tuple[float, float, float], bool, float]:
    """Parse (q_cart_tpiba, epsil, tr2_ph) from standard QE ph.x &INPUTPH input text."""
    tr2_m = re.search(r"tr2_ph\s*=\s*([0-9eEdD.+-]+)", input_text, re.IGNORECASE)
    tr2_ph = float(tr2_m.group(1).replace("d", "e").replace("D", "e")) if tr2_m else 1.0e-12
    epsil = bool(re.search(r"epsil\s*=\s*\.true\.", input_text, re.IGNORECASE))
    # q-vector sits on the first non-empty line after the '/' closing &INPUTPH
    q_vec = (0.0, 0.0, 0.0)
    parts = re.split(r"^\s*/\s*$", input_text, maxsplit=1, flags=re.MULTILINE)
    if len(parts) == 2:
        for line in parts[1].splitlines():
            toks = line.strip().split()
            if len(toks) >= 3:
                try:
                    q_vec = (
                        float(toks[0].replace("d", "e").replace("D", "e")),
                        float(toks[1].replace("d", "e").replace("D", "e")),
                        float(toks[2].replace("d", "e").replace("D", "e")),
                    )
                    break
                except ValueError:
                    continue
    return q_vec, epsil, tr2_ph


def _fast_check_pw_eligible(system: DFTSystem) -> bool:
    """Cheap pre-filter on QE input text before invoking pw.x EXPORT."""
    if system.program != "pw" or system.depends_on is not None:
        return False
    txt = system.input_text
    if re.search(r"input_dft\s*=\s*['\"].*(b3lyp|gaupbe)", txt, re.IGNORECASE):
        return False
    if re.search(r"calculation\s*=\s*['\"](relax|vc-relax|md|vc-md|nscf|bands)", txt, re.IGNORECASE):
        return False
    if re.search(r"K_POINTS\s*[\(\{]?\s*gamma", txt, re.IGNORECASE):
        return False
    return True


class QEStateExporter:
    """Warm `pw.x` daemon (`QE_BATCH_DAEMON=1`) that runs `EXPORT` to produce VYV1 files.

    Reuses one persistent process (~0.05-0.15s per unique input) and caches exported
    VYV1 files by SHA-256 of the rewritten input text so repeated templates cost ~0 ms.
    """

    def __init__(
        self,
        *,
        qe_bin_dir: Path = Path("/opt/qe-vyvanse/bin"),
        gpu_index: int = 0,
        cache_dir: Path | None = None,
    ) -> None:
        self.exe = qe_bin_dir / "pw.x"
        self.gpu_index = gpu_index
        self._owns_cache = cache_dir is None
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(
            tempfile.mkdtemp(prefix=f"vyv-export-g{gpu_index}-")
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._tmpdir = self.cache_dir / "_tmp"
        self._tmpdir.mkdir(parents=True, exist_ok=True)
        self._nvhpc_env = discover_nvhpc_env()
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._header_cache: dict[str, tuple[Path, VYV1Header]] = {}
        self._sticky_inputs: set[str] = set()  # set by decks the running pw.x has already read

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = build_qe_env(
            gpu_index=self.gpu_index,
            nvhpc_env=self._nvhpc_env,
            extra_env={"QE_BATCH_DAEMON": "1"},
            tmpdir=self._tmpdir,
        )
        self._proc = subprocess.Popen(
            [str(self.exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"QEStateExporter pw.x failed to start:\n{err}")
            if "VYVANSE_READY" in line:
                break

    @staticmethod
    def _digest(system: DFTSystem) -> str:
        key_src = f"{system.pseudo_dir or ''}\n{system.input_text}"
        return hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:20]

    def discard(self, system: DFTSystem) -> None:
        """Drop the cached export of a system that will not be run again (e.g. one relaxation step)."""
        digest = self._digest(system)
        with self._lock:
            self._header_cache.pop(digest, None)
            (self.cache_dir / f"{digest}.vyv1").unlink(missing_ok=True)
            shutil.rmtree(self.cache_dir / f"job_{digest}", ignore_errors=True)

    def export_system(self, system: DFTSystem) -> tuple[Path, VYV1Header]:
        """Export one DFTSystem via `pw.x` `init_run()` -> VYV1 binary file (cached)."""
        pseudo_dir = system.pseudo_dir
        digest = self._digest(system)

        with self._lock:
            if digest in self._header_cache:
                vyv_p, hdr = self._header_cache[digest]
                if vyv_p.is_file():
                    return vyv_p, hdr

            vyv_path = self.cache_dir / f"{digest}.vyv1"
            if vyv_path.is_file():
                hdr = read_vyv1_header(vyv_path)
                self._header_cache[digest] = (vyv_path, hdr)
                return vyv_path, hdr

            job_dir = self.cache_dir / f"job_{digest}"
            out_dir = job_dir / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            inp_path = job_dir / "pw.in"
            rewritten = rewrite_qe_paths(
                system.input_text,
                outdir=out_dir,
                pseudo_dir=pseudo_dir,
            )
            inp_path.write_text(rewritten)

            sticky = {name.lower() for name in _STICKY_INPUTS.findall(re.sub(r"!.*", "", system.input_text))}
            if not self._sticky_inputs <= sticky:
                self._stop()
            self._ensure_started()
            self._sticky_inputs |= sticky
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(f"EXPORT\n{inp_path}\n{vyv_path}\n")
            self._proc.stdin.flush()

            rc = -1
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    err = self._proc.stderr.read() if self._proc.stderr else ""
                    self._proc = None
                    raise RuntimeError(f"QEStateExporter died while exporting {system.name}:\n{err}")
                if line.startswith("VYVANSE_DONE"):
                    parts = line.strip().split()
                    rc = int(parts[1]) if len(parts) > 1 else 0
                    break
            if rc != 0 or not vyv_path.is_file():
                raise RuntimeError(f"QEStateExporter failed (rc={rc}) for system {system.name}")

            hdr = read_vyv1_header(vyv_path)
            self._header_cache[digest] = (vyv_path, hdr)
            return vyv_path, hdr

    def _stop(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=5.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._sticky_inputs.clear()

    def close(self) -> None:
        with self._lock:
            self._stop()
            if self._owns_cache and self.cache_dir.exists():
                shutil.rmtree(self.cache_dir, ignore_errors=True)

    def __enter__(self) -> "QEStateExporter":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def _forces_buffer(header: VYV1Header, n: int) -> ctypes.Array[ctypes.c_double]:
    if header.forces_unsupported_reason:
        raise ValueError(header.forces_unsupported_reason)
    return (ctypes.c_double * (3 * header.nat * n))()


def _make_dft_results(
    *,
    names: Sequence[str],
    gpu_index: int,
    nspin: int,
    noncolin: int,
    batch_width: int,
    conv: Sequence[int],
    iters: Sequence[int],
    etot: Sequence[float],
    ef: Sequence[float],
    mag: Sequence[float],
    wall: Sequence[float],
    nat: int,
    forces: Sequence[float] | None,
) -> list[DFTResult]:
    results: list[DFTResult] = []
    for i, name in enumerate(names):
        mx, my, mz, amag = float(mag[4 * i]), float(mag[4 * i + 1]), float(mag[4 * i + 2]), float(mag[4 * i + 3])
        if noncolin:
            tot_mag: list[float] | None = [mx, my, mz]
            abs_m: float | None = amag
        elif nspin == 2:
            tot_mag = [mz]
            abs_m = amag
        else:
            tot_mag = None
            abs_m = None
        is_conv = bool(conv[i])
        e_ry = float(etot[i])
        results.append(
            DFTResult(
                name=name,
                program="pw",
                converged=is_conv,
                job_done=True,
                returncode=0 if is_conv else 1,
                wall_s=float(wall[i]),
                qe_wall_s=float(wall[i]),
                free_energy_ry=e_ry,
                free_energy_ev=e_ry * RY_TO_EV,
                fermi_ev=float(ef[i]),
                scf_iters=int(iters[i]),
                total_mag_mub=tot_mag,
                abs_mag_mub=abs_m,
                gpu_index=gpu_index,
                np_ranks=1,
                nk_pools=1,
                multi_slots=batch_width,
                forces_ry_bohr=None if forces is None else [
                    list(forces[3 * (i * nat + na) : 3 * (i * nat + na) + 3]) for na in range(nat)
                ],
            )
        )
    return results


class TensorBatchedDFT:
    """True Single-GPU Batched-`B` Kohn-Sham DFT Engine (ONE CUDA context, ZERO MPS).

    All `B` active systems live together as contiguous `[B, ...]` GPU tensors inside
    a single CUDA context with TorchSim-style in-flight slot eviction and hot-swapping.
    """

    def __init__(
        self,
        gpu_id: int = 0,
        *,
        qe_bin_dir: Path = Path("/opt/qe-vyvanse/bin"),
        cache_dir: Path | None = None,
        max_vram_fraction: float = 0.72,
        telemetry_interval_s: float = 0.1,
    ) -> None:
        self.gpu_id = gpu_id
        self.qe_bin_dir = Path(qe_bin_dir)
        self.max_vram_fraction = max_vram_fraction
        self.telemetry_interval_s = telemetry_interval_s
        self._lib = _load_batched_lib()
        self._handle: int | None = self._lib.vyvanse_batch_create(int(gpu_id))
        if not self._handle:
            raise RuntimeError(f"Failed to create BatchedGPUEngine on GPU {gpu_id}")
        self._exporter: QEStateExporter | None = None
        self._cache_dir = cache_dir
        self._lock = threading.Lock()
        gpus = discover_gpus()
        dev = next((g for g in gpus if g.index == gpu_id), None)
        self._total_vram_mb = dev.total_vram_mb if dev is not None else 143771

    def _get_exporter(self) -> QEStateExporter:
        if self._exporter is None:
            self._exporter = QEStateExporter(
                qe_bin_dir=self.qe_bin_dir,
                gpu_index=self.gpu_id,
                cache_dir=self._cache_dir,
            )
        return self._exporter

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._lib.vyvanse_batch_destroy(self._handle)
                self._handle = None
            if self._exporter is not None:
                self._exporter.close()
                self._exporter = None

    def __enter__(self) -> "TensorBatchedDFT":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _run_vyv_files_raw(
        self,
        vyv_paths: Sequence[Path],
        header: VYV1Header,
        names: Sequence[str],
        *,
        batch_width: int | None = None,
        max_scf_iter: int = 100,
        shared_template_mode: bool = False,
        forces: bool = False,
    ) -> tuple[list[DFTResult], int]:
        n = len(vyv_paths)
        frc = _forces_buffer(header, n) if forces else None
        b_width = batch_width or choose_batch_width(
            header, n, gpu_total_vram_mb=self._total_vram_mb, max_vram_fraction=self.max_vram_fraction,
            shared_lattice=shared_template_mode,
        )
        b_width = max(1, min(b_width, n))

        c_paths = (ctypes.c_char_p * n)(*[str(p).encode("utf-8") for p in vyv_paths])
        conv = (ctypes.c_int * n)()
        iters = (ctypes.c_int * n)()
        etot = (ctypes.c_double * n)()
        ef = (ctypes.c_double * n)()
        dr2 = (ctypes.c_double * n)()
        mag = (ctypes.c_double * (4 * n))()
        wall = (ctypes.c_double * n)()

        with self._lock:
            if self._handle is None:
                raise RuntimeError("TensorBatchedDFT engine has been closed.")
            rc = self._lib.vyvanse_batch_run_files(
                self._handle,
                n,
                c_paths,
                b_width,
                max_scf_iter,
                1 if shared_template_mode else 0,
                (ctypes.c_int * 6)(*header.fft_box),
                conv,
                iters,
                etot,
                ef,
                dr2,
                mag,
                wall,
                frc,
            )
        if rc != 0:
            raise RuntimeError(f"vyvanse_batch_run_files failed with rc={rc} on GPU {self.gpu_id}")

        results = _make_dft_results(
            names=names,
            gpu_index=self.gpu_id,
            nspin=header.nspin,
            noncolin=header.noncolin,
            batch_width=b_width,
            conv=conv,
            iters=iters,
            etot=etot,
            ef=ef,
            mag=mag,
            wall=wall,
            nat=header.nat,
            forces=frc,
        )
        return results, b_width

    def _run_perturbed_raw(
        self,
        template_vyv: Path,
        header: VYV1Header,
        n_total: int,
        names: Sequence[str],
        *,
        tau_batch_alat: Sequence[Sequence[Sequence[float]]] | Sequence[float] | None = None,
        angles_batch_deg: Sequence[tuple[float, float]] | None = None,
        batch_width: int | None = None,
        max_scf_iter: int = 100,
        disable_sym_on_disp: bool = True,
        forces: bool = False,
    ) -> tuple[list[DFTResult], int, float]:
        frc = _forces_buffer(header, n_total) if forces else None
        b_width = batch_width or choose_batch_width(
            header, n_total, gpu_total_vram_mb=self._total_vram_mb, max_vram_fraction=self.max_vram_fraction
        )
        b_width = max(1, min(b_width, n_total))

        tau_ptr = None
        if tau_batch_alat is not None:
            flat_tau: list[float] = []
            # Accept either flat [N*nat*3] or nested [N][nat][3]
            first = tau_batch_alat[0] if len(tau_batch_alat) > 0 else None
            if isinstance(first, (int, float)):
                flat_tau = [float(x) for x in tau_batch_alat]  # type: ignore[arg-type]
            else:
                for struct_tau in tau_batch_alat:  # type: ignore[union-attr]
                    for atom_xyz in struct_tau:  # type: ignore[union-attr]
                        flat_tau.extend((float(atom_xyz[0]), float(atom_xyz[1]), float(atom_xyz[2])))
            expected = n_total * header.nat * 3
            if len(flat_tau) != expected:
                raise ValueError(f"Expected {expected} tau coordinates (N*nat*3), got {len(flat_tau)}")
            tau_ptr = (ctypes.c_double * expected)(*flat_tau)

        ang_ptr = None
        if angles_batch_deg is not None:
            if len(angles_batch_deg) != n_total:
                raise ValueError(f"Expected {n_total} (theta, phi) angle pairs, got {len(angles_batch_deg)}")
            flat_ang: list[float] = []
            for th_deg, ph_deg in angles_batch_deg:
                flat_ang.append(math.radians(float(th_deg)))
                flat_ang.append(math.radians(float(ph_deg)))
            ang_ptr = (ctypes.c_double * (2 * n_total))(*flat_ang)

        conv = (ctypes.c_int * n_total)()
        iters = (ctypes.c_int * n_total)()
        etot = (ctypes.c_double * n_total)()
        ef = (ctypes.c_double * n_total)()
        dr2 = (ctypes.c_double * n_total)()
        mag = (ctypes.c_double * (4 * n_total))()
        wall = (ctypes.c_double * n_total)()
        setup_s = ctypes.c_double(0.0)

        with self._lock:
            if self._handle is None:
                raise RuntimeError("TensorBatchedDFT engine has been closed.")
            rc = self._lib.vyvanse_batch_run_perturbed(
                self._handle,
                str(template_vyv).encode("utf-8"),
                n_total,
                tau_ptr,
                ang_ptr,
                1 if disable_sym_on_disp else 0,
                b_width,
                max_scf_iter,
                conv,
                iters,
                etot,
                ef,
                dr2,
                mag,
                wall,
                ctypes.byref(setup_s),
                frc,
            )
        if rc != 0:
            raise RuntimeError(f"vyvanse_batch_run_perturbed failed with rc={rc} on GPU {self.gpu_id}")

        results = _make_dft_results(
            names=names,
            gpu_index=self.gpu_id,
            nspin=header.nspin,
            noncolin=header.noncolin,
            batch_width=b_width,
            conv=conv,
            iters=iters,
            etot=etot,
            ef=ef,
            mag=mag,
            wall=wall,
            nat=header.nat,
            forces=frc,
        )
        return results, b_width, float(setup_s.value)

    def _run_phonon_raw(
        self,
        vyv_path: Path,
        header: VYV1Header,
        q_points: Sequence[tuple[float, float, float]],
        epsil_flags: Sequence[bool],
        names: Sequence[str],
        *,
        tr2_ph: float = 1.0e-14,
    ) -> list[DFTResult]:
        if header.is_hybrid or not header.is_supported:
            reason = header.unsupported_reason or "hybrid functional (no EXX response)"
            raise ValueError(f"Phonon DFPT is unsupported for {vyv_path.stem}: {reason}")
        n_q = len(q_points)
        nmodes = 3 * header.nat
        flat_q: list[float] = []
        for q in q_points:
            flat_q.extend((float(q[0]), float(q[1]), float(q[2])))
        q_arr = (ctypes.c_double * (3 * n_q))(*flat_q)
        eps_arr = (ctypes.c_int * n_q)(*[1 if e else 0 for e in epsil_flags])
        conv = (ctypes.c_int * n_q)()
        iters = (ctypes.c_int * n_q)()
        freqs = (ctypes.c_double * (n_q * nmodes))()
        eps_out = (ctypes.c_double * (n_q * 9))()
        wall = (ctypes.c_double * n_q)()

        with self._lock:
            if self._handle is None:
                raise RuntimeError("TensorBatchedDFT engine has been closed.")
            rc = self._lib.vyvanse_batch_run_phonon_dfpt(
                self._handle,
                str(vyv_path).encode("utf-8"),
                n_q,
                q_arr,
                eps_arr,
                float(tr2_ph),
                conv,
                iters,
                freqs,
                eps_out,
                wall,
            )
        if rc != 0:
            raise RuntimeError(f"vyvanse_batch_run_phonon_dfpt failed with rc={rc} on GPU {self.gpu_id}")

        results: list[DFTResult] = []
        for iq in range(n_q):
            q_freqs = [float(freqs[iq * nmodes + m]) for m in range(nmodes)]
            eps_val = float(eps_out[iq * 9 + 0]) if epsil_flags[iq] else None
            eps_tensor = [float(eps_out[iq * 9 + k]) for k in range(9)] if epsil_flags[iq] else None
            results.append(
                DFTResult(
                    name=names[iq],
                    program="ph",
                    converged=bool(conv[iq]),
                    job_done=bool(conv[iq]),
                    returncode=0 if conv[iq] else 1,
                    wall_s=float(wall[iq]),
                    qe_wall_s=float(wall[iq]),
                    scf_iters=int(iters[iq]),
                    eps_inf=eps_val,
                    freqs_cm1=q_freqs,
                    gpu_index=self.gpu_id,
                    multi_slots=n_q * nmodes,
                )
            )
        return results

    def run_phonon_batch(
        self,
        pw_template: DFTSystem | Path | str,
        q_points: Sequence[tuple[float, float, float]],
        *,
        epsil_flags: Sequence[bool] | None = None,
        tr2_ph: float = 1.0e-14,
        names: Sequence[str] | None = None,
    ) -> BatchSummary:
        """Run B_q phonon q-points (B_q * 3 * nat modes) SIMULTANEOUSLY in ONE GPU batch!"""
        t_start = time.perf_counter()
        if isinstance(pw_template, DFTSystem):
            t_exp0 = time.perf_counter()
            vyv_path, header = self._get_exporter().export_system(pw_template)
            boot_s = time.perf_counter() - t_exp0
            base_name = pw_template.name
        else:
            vyv_path = Path(pw_template)
            header = read_vyv1_header(vyv_path)
            boot_s = 0.0
            base_name = vyv_path.stem

        n_q = len(q_points)
        eps_f = list(epsil_flags) if epsil_flags is not None else [False] * n_q
        item_names = list(names) if names is not None else [f"{base_name}_q{i:03d}" for i in range(n_q)]

        monitor = GPUTelemetryMonitor([self.gpu_id], interval_s=self.telemetry_interval_s)
        monitor.start()
        try:
            t_run0 = time.perf_counter()
            results = self._run_phonon_raw(
                vyv_path, header, q_points, eps_f, item_names, tr2_ph=tr2_ph
            )
            run_wall_s = time.perf_counter() - t_run0
        finally:
            telemetry = monitor.stop()

        n_ok = sum(1 for r in results if r.converged)
        sum_wall = sum(r.wall_s for r in results)
        return BatchSummary(
            strategy=f"tensor_batched_dfpt_Bq{n_q}_M{n_q * 3 * header.nat}",
            n_systems=n_q,
            n_succeeded=n_ok,
            n_failed=n_q - n_ok,
            total_wall_s=run_wall_s,
            sum_system_wall_s=sum_wall,
            effective_parallelism=sum_wall / max(run_wall_s, 1e-6),
            max_concurrent_active=n_q * 3 * header.nat,
            gpu_ids=[self.gpu_id],
            results=results,
            telemetry=telemetry,
            worker_boot_s=boot_s,
            throughput_sys_per_s=n_q / max(run_wall_s, 1e-6),
        )

    def run_perturbed(
        self,
        template: DFTSystem | Path | str,
        *,
        n_total: int | None = None,
        tau_batch_alat: Sequence[Sequence[Sequence[float]]] | Sequence[float] | None = None,
        angles_batch_deg: Sequence[tuple[float, float]] | None = None,
        batch_width: int | None = None,
        max_scf_iter: int = 100,
        disable_sym_on_disp: bool = True,
        names: Sequence[str] | None = None,
        forces: bool = False,
    ) -> BatchSummary:
        """Solve N displaced structures and/or spin-angle rotations from ONE template on 1 GPU.

        Exports the template once (cached), constructs all N local potentials, NLCC cores,
        Ewald energies, and rotated magnetizations on GPU, and solves all N in true `[B, ...]`
        tensors with TorchSim-style in-flight slot eviction inside ONE CUDA context.
        """
        t_start = time.perf_counter()
        if isinstance(template, DFTSystem):
            t_exp0 = time.perf_counter()
            vyv_path, header = self._get_exporter().export_system(template)
            boot_s = time.perf_counter() - t_exp0
            base_name = template.name
        else:
            vyv_path = Path(template)
            header = read_vyv1_header(vyv_path)
            boot_s = 0.0
            base_name = vyv_path.stem

        if not header.is_supported:
            raise ValueError(
                f"Template '{base_name}' is unsupported by TensorBatchedDFT: {header.unsupported_reason}"
            )

        if n_total is None:
            if angles_batch_deg is not None:
                n_total = len(angles_batch_deg)
            elif tau_batch_alat is not None:
                first = tau_batch_alat[0]
                n_total = len(tau_batch_alat) // (header.nat * 3) if isinstance(first, (int, float)) else len(tau_batch_alat)
            else:
                raise ValueError("Provide at least one of n_total, tau_batch_alat, or angles_batch_deg.")

        item_names = list(names) if names is not None else [f"{base_name}_{i:04d}" for i in range(n_total)]
        monitor = GPUTelemetryMonitor([self.gpu_id], interval_s=self.telemetry_interval_s)
        monitor.start()
        try:
            t_run0 = time.perf_counter()
            results, b_width, setup_s = self._run_perturbed_raw(
                vyv_path,
                header,
                n_total,
                item_names,
                tau_batch_alat=tau_batch_alat,
                angles_batch_deg=angles_batch_deg,
                batch_width=batch_width,
                max_scf_iter=max_scf_iter,
                disable_sym_on_disp=disable_sym_on_disp,
                forces=forces,
            )
            run_wall_s = time.perf_counter() - t_run0
        finally:
            telemetry = monitor.stop()

        total_wall_s = time.perf_counter() - t_start
        n_ok = sum(1 for r in results if r.converged)
        sum_wall = sum(r.wall_s for r in results)
        return BatchSummary(
            strategy=f"tensor_batched_B{b_width}",
            n_systems=n_total,
            n_succeeded=n_ok,
            n_failed=n_total - n_ok,
            total_wall_s=run_wall_s,
            sum_system_wall_s=sum_wall,
            effective_parallelism=sum_wall / max(run_wall_s, 1e-6),
            max_concurrent_active=b_width,
            gpu_ids=[self.gpu_id],
            results=results,
            telemetry=telemetry,
            worker_boot_s=boot_s + setup_s,
            throughput_sys_per_s=n_total / max(run_wall_s, 1e-6),
        )

    def run_systems(
        self,
        systems: Sequence[DFTSystem],
        *,
        batch_width: int | None = None,
        max_scf_iter: int = 100,
        shared_template_mode: bool = False,
        max_fft_growth: float = MAX_FFT_GROWTH,
        forces: bool = False,
    ) -> BatchSummary:
        """Run arbitrary DFTSystem list on 1 GPU via shape-bucketed `[B, ...]` tensor batching.

        Supports NC & USPP+double-grid LDA/PBE/PBEsol SCF (`nspin=1,2,4`, SOC, NLCC),
        Hybrid EXX (`HSE06`/`PBE0`/`HF`), and Phonon DFPT (`ph.x` + `epsil`), all inside
        ONE CUDA context with ZERO MPS.
        """
        n_total = len(systems)
        if n_total == 0:
            raise ValueError("systems must not be empty.")

        monitor = GPUTelemetryMonitor([self.gpu_id], interval_s=self.telemetry_interval_s)
        monitor.start()
        t_start = time.perf_counter()

        out_results: list[DFTResult | None] = [None] * n_total
        exported: list[ExportedSystem] = []
        sys_by_name: dict[str, DFTSystem] = {s.name: s for s in systems}
        exported_by_name: dict[str, tuple[Path, VYV1Header]] = {}
        ph_groups: dict[str, list[tuple[int, DFTSystem]]] = {}

        t_exp0 = time.perf_counter()
        exporter = self._get_exporter()
        for idx, sys_obj in enumerate(systems):
            if sys_obj.program == "ph":
                if not sys_obj.depends_on or sys_obj.depends_on not in sys_by_name:
                    raise ValueError(
                        f"Phonon system '{sys_obj.name}' must set depends_on to a pw system in the batch."
                    )
                ph_groups.setdefault(sys_obj.depends_on, []).append((idx, sys_obj))
                continue
            if not _fast_check_pw_eligible(sys_obj):
                raise ValueError(f"System '{sys_obj.name}' is not supported by TensorBatchedDFT.")
            vyv_path, hdr = exporter.export_system(sys_obj)
            if not hdr.is_supported:
                raise ValueError(f"System '{sys_obj.name}' unsupported: {hdr.unsupported_reason}")
            exported_by_name[sys_obj.name] = (vyv_path, hdr)
            exported.append(ExportedSystem(idx, sys_obj, vyv_path, hdr))
        export_s = time.perf_counter() - t_exp0

        max_b_used = 1
        try:
            t_solve0 = time.perf_counter()
            for bucket in make_buckets(exported, max_fft_growth):
                res_list, b_used = self._run_vyv_files_raw(
                    [e.vyv_path for e in bucket.entries],
                    bucket.header,
                    [e.system.name for e in bucket.entries],
                    batch_width=batch_width,
                    max_scf_iter=max_scf_iter,
                    shared_template_mode=shared_template_mode,
                    forces=forces,
                )
                max_b_used = max(max_b_used, b_used)
                for e, res in zip(bucket.entries, res_list):
                    out_results[e.index] = res

            # Solve all grouped phonon DFPT systems in true multi-q GPU batches!
            for dep_name, ph_entries in ph_groups.items():
                dep_vyv, dep_hdr = exported_by_name[dep_name]
                if dep_hdr.nspin != 1 or dep_hdr.noncolin != 0 or dep_hdr.gamma_only != 0:
                    raise ValueError(
                        f"Phonon DFPT prerequisite '{dep_name}' requires spin-unpolarized k-mesh SCF."
                    )
                q_pts: list[tuple[float, float, float]] = []
                eps_flags: list[bool] = []
                p_names: list[str] = []
                min_tr2 = 1.0e-12
                for _, ph_sys in ph_entries:
                    qv, ep, t2 = _parse_ph_input(ph_sys.input_text)
                    q_pts.append(qv)
                    eps_flags.append(ep)
                    p_names.append(ph_sys.name)
                    min_tr2 = min(min_tr2, t2)
                ph_res = self._run_phonon_raw(
                    dep_vyv, dep_hdr, q_pts, eps_flags, p_names, tr2_ph=min_tr2
                )
                max_b_used = max(max_b_used, len(ph_entries) * 3 * dep_hdr.nat)
                for (orig_idx, _), res in zip(ph_entries, ph_res):
                    out_results[orig_idx] = res

            solve_wall_s = time.perf_counter() - t_solve0
        finally:
            telemetry = monitor.stop()

        total_wall_s = time.perf_counter() - t_start
        final_results = [r for r in out_results if r is not None]
        n_ok = sum(1 for r in final_results if r.converged)
        sum_wall = sum(r.wall_s for r in final_results)
        return BatchSummary(
            strategy=f"tensor_batched_B{max_b_used}",
            n_systems=n_total,
            n_succeeded=n_ok,
            n_failed=n_total - n_ok,
            total_wall_s=total_wall_s,
            sum_system_wall_s=sum_wall,
            effective_parallelism=sum_wall / max(solve_wall_s, 1e-6),
            max_concurrent_active=max_b_used,
            gpu_ids=[self.gpu_id],
            results=final_results,
            telemetry=telemetry,
            worker_boot_s=export_s,
            throughput_sys_per_s=n_total / max(total_wall_s, 1e-6),
        )


class MultiGPUTensorPool:
    """Multi-GPU pool of true TensorBatchedDFT engines (1 CUDA context per GPU, ZERO MPS).

    On a 4x H200 node, spawns 4 persistent `TensorBatchedDFT` engines inside ONE Python
    process and runs all 4 GPUs concurrently via GIL-releasing `ctypes` worker threads.
    """

    def __init__(
        self,
        gpu_ids: Sequence[int] | None = None,
        *,
        qe_bin_dir: Path = Path("/opt/qe-vyvanse/bin"),
        cache_dir: Path | None = None,
        max_vram_fraction: float = 0.72,
        telemetry_interval_s: float = 0.1,
    ) -> None:
        if gpu_ids is None:
            gpus: list[GPUDevice] = discover_gpus()
            self.gpu_ids = [g.index for g in gpus]
        else:
            self.gpu_ids = [int(g) for g in gpu_ids]
        if not self.gpu_ids:
            raise RuntimeError("No GPUs available for MultiGPUTensorPool.")

        self.qe_bin_dir = Path(qe_bin_dir)
        self.telemetry_interval_s = telemetry_interval_s
        self._owns_cache = cache_dir is None
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(
            tempfile.mkdtemp(prefix="vyv-multipool-")
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Create 1 BatchedGPUEngine per GPU in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.gpu_ids)) as ex:
            futs = [
                ex.submit(
                    TensorBatchedDFT,
                    gid,
                    qe_bin_dir=self.qe_bin_dir,
                    cache_dir=self.cache_dir,
                    max_vram_fraction=max_vram_fraction,
                    telemetry_interval_s=telemetry_interval_s,
                )
                for gid in self.gpu_ids
            ]
            self.engines: list[TensorBatchedDFT] = [f.result() for f in futs]

    def close(self) -> None:
        for eng in self.engines:
            eng.close()
        if self._owns_cache and self.cache_dir.exists():
            shutil.rmtree(self.cache_dir, ignore_errors=True)

    def __enter__(self) -> "MultiGPUTensorPool":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def run_phonon_batch(
        self,
        pw_template: DFTSystem | Path | str,
        q_points: Sequence[tuple[float, float, float]],
        *,
        epsil_flags: Sequence[bool] | None = None,
        tr2_ph: float = 1.0e-14,
        names: Sequence[str] | None = None,
    ) -> BatchSummary:
        """Shard B_q phonon q-points across all GPUs in the pool, running batched DFPT in parallel."""
        t_exp0 = time.perf_counter()
        if isinstance(pw_template, DFTSystem):
            vyv_path, header = self.engines[0]._get_exporter().export_system(pw_template)
            boot_s = time.perf_counter() - t_exp0
            base_name = pw_template.name
        else:
            vyv_path = Path(pw_template)
            header = read_vyv1_header(vyv_path)
            boot_s = 0.0
            base_name = vyv_path.stem

        n_q = len(q_points)
        if n_q == 0:
            raise ValueError("q_points must not be empty.")
        eps_f = list(epsil_flags) if epsil_flags is not None else [False] * n_q
        item_names = list(names) if names is not None else [f"{base_name}_q{i:03d}" for i in range(n_q)]

        n_gpus = min(len(self.engines), n_q)
        shards: list[tuple[int, int]] = []
        base_sz, rem = divmod(n_q, n_gpus)
        pos = 0
        for g in range(n_gpus):
            sz = base_sz + (1 if g < rem else 0)
            shards.append((pos, pos + sz))
            pos += sz

        monitor = GPUTelemetryMonitor(self.gpu_ids[:n_gpus], interval_s=self.telemetry_interval_s)
        monitor.start()
        t_run0 = time.perf_counter()
        results: list[DFTResult | None] = [None] * n_q

        def _worker(g_idx: int, lo: int, hi: int) -> tuple[int, int, list[DFTResult]]:
            eng = self.engines[g_idx]
            res_sub = eng._run_phonon_raw(
                vyv_path,
                header,
                q_points[lo:hi],
                eps_f[lo:hi],
                item_names[lo:hi],
                tr2_ph=tr2_ph,
            )
            return lo, hi, res_sub

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as ex:
                futs = [ex.submit(_worker, g, lo, hi) for g, (lo, hi) in enumerate(shards)]
                for f in futs:
                    lo, hi, res_sub = f.result()
                    results[lo:hi] = res_sub
            run_wall_s = time.perf_counter() - t_run0
        finally:
            telemetry = monitor.stop()

        final_results = [r for r in results if r is not None]
        n_ok = sum(1 for r in final_results if r.converged)
        sum_wall = sum(r.wall_s for r in final_results)
        return BatchSummary(
            strategy=f"multi_gpu_tensor_pool_{n_gpus}g_dfpt_Bq{n_q}_M{n_q * 3 * header.nat}",
            n_systems=n_q,
            n_succeeded=n_ok,
            n_failed=n_q - n_ok,
            total_wall_s=run_wall_s,
            sum_system_wall_s=sum_wall,
            effective_parallelism=sum_wall / max(run_wall_s, 1e-6),
            max_concurrent_active=n_q * 3 * header.nat,
            gpu_ids=list(self.gpu_ids[:n_gpus]),
            results=final_results,
            telemetry=telemetry,
            worker_boot_s=boot_s,
            throughput_sys_per_s=n_q / max(run_wall_s, 1e-6),
        )

    def run_perturbed(
        self,
        template: DFTSystem | Path | str,
        *,
        n_total: int | None = None,
        tau_batch_alat: Sequence[Sequence[Sequence[float]]] | Sequence[float] | None = None,
        angles_batch_deg: Sequence[tuple[float, float]] | None = None,
        batch_width_per_gpu: int | None = None,
        max_scf_iter: int = 100,
        disable_sym_on_disp: bool = True,
        names: Sequence[str] | None = None,
        forces: bool = False,
    ) -> BatchSummary:
        """Shard N perturbations across all GPUs in the pool, running true `[B, ...]` batches in parallel."""
        t_exp0 = time.perf_counter()
        if isinstance(template, DFTSystem):
            vyv_path, header = self.engines[0]._get_exporter().export_system(template)
            boot_s = time.perf_counter() - t_exp0
            base_name = template.name
        else:
            vyv_path = Path(template)
            header = read_vyv1_header(vyv_path)
            boot_s = 0.0
            base_name = vyv_path.stem

        if not header.is_supported:
            raise ValueError(
                f"Template '{base_name}' is unsupported by MultiGPUTensorPool: {header.unsupported_reason}"
            )

        # Normalize tau to list-of-structures [N][nat][3] if provided
        tau_structs: list[list[list[float]]] | None = None
        if tau_batch_alat is not None:
            first = tau_batch_alat[0]
            if isinstance(first, (int, float)):
                stride = header.nat * 3
                n_inferred = len(tau_batch_alat) // stride
                tau_structs = [
                    [
                        [
                            float(tau_batch_alat[i * stride + a * 3 + 0]),  # type: ignore[arg-type]
                            float(tau_batch_alat[i * stride + a * 3 + 1]),  # type: ignore[arg-type]
                            float(tau_batch_alat[i * stride + a * 3 + 2]),  # type: ignore[arg-type]
                        ]
                        for a in range(header.nat)
                    ]
                    for i in range(n_inferred)
                ]
            else:
                tau_structs = [
                    [[float(xyz[0]), float(xyz[1]), float(xyz[2])] for xyz in st]  # type: ignore[union-attr]
                    for st in tau_batch_alat  # type: ignore[union-attr]
                ]

        ang_list: list[tuple[float, float]] | None = (
            [(float(a[0]), float(a[1])) for a in angles_batch_deg] if angles_batch_deg is not None else None
        )

        if n_total is None:
            if ang_list is not None:
                n_total = len(ang_list)
            elif tau_structs is not None:
                n_total = len(tau_structs)
            else:
                raise ValueError("Provide at least one of n_total, tau_batch_alat, or angles_batch_deg.")

        item_names = list(names) if names is not None else [f"{base_name}_{i:04d}" for i in range(n_total)]

        # Even contiguous sharding across active GPUs (only use min(n_total, len(engines)) GPUs)
        n_gpus = min(len(self.engines), n_total)
        shards: list[tuple[int, int]] = []
        base_sz, rem = divmod(n_total, n_gpus)
        pos = 0
        for g in range(n_gpus):
            sz = base_sz + (1 if g < rem else 0)
            shards.append((pos, pos + sz))
            pos += sz

        monitor = GPUTelemetryMonitor(self.gpu_ids[:n_gpus], interval_s=self.telemetry_interval_s)
        monitor.start()
        t_run0 = time.perf_counter()
        results: list[DFTResult | None] = [None] * n_total
        total_b_active = 0
        max_setup_s = 0.0

        def _worker(g_idx: int, lo: int, hi: int) -> tuple[int, int, list[DFTResult], int, float]:
            eng = self.engines[g_idx]
            res_sub, b_used, setup_s = eng._run_perturbed_raw(
                vyv_path,
                header,
                hi - lo,
                item_names[lo:hi],
                tau_batch_alat=tau_structs[lo:hi] if tau_structs is not None else None,
                angles_batch_deg=ang_list[lo:hi] if ang_list is not None else None,
                batch_width=batch_width_per_gpu,
                max_scf_iter=max_scf_iter,
                disable_sym_on_disp=disable_sym_on_disp,
                forces=forces,
            )
            return lo, hi, res_sub, b_used, setup_s

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as ex:
                futs = [ex.submit(_worker, g, lo, hi) for g, (lo, hi) in enumerate(shards)]
                for f in futs:
                    lo, hi, res_sub, b_used, setup_s = f.result()
                    results[lo:hi] = res_sub
                    total_b_active += b_used
                    max_setup_s = max(max_setup_s, setup_s)
            run_wall_s = time.perf_counter() - t_run0
        finally:
            telemetry = monitor.stop()

        final_results = [r for r in results if r is not None]
        n_ok = sum(1 for r in final_results if r.converged)
        sum_wall = sum(r.wall_s for r in final_results)
        return BatchSummary(
            strategy=f"multi_gpu_tensor_pool_{n_gpus}g_B{total_b_active}",
            n_systems=n_total,
            n_succeeded=n_ok,
            n_failed=n_total - n_ok,
            total_wall_s=run_wall_s,
            sum_system_wall_s=sum_wall,
            effective_parallelism=sum_wall / max(run_wall_s, 1e-6),
            max_concurrent_active=total_b_active,
            gpu_ids=list(self.gpu_ids[:n_gpus]),
            results=final_results,
            telemetry=telemetry,
            worker_boot_s=boot_s + max_setup_s,
            throughput_sys_per_s=n_total / max(run_wall_s, 1e-6),
        )

    def run_systems(
        self,
        systems: Sequence[DFTSystem],
        *,
        batch_width_per_gpu: int | None = None,
        max_scf_iter: int = 100,
        shared_template_mode: bool = False,
        max_fft_growth: float = MAX_FFT_GROWTH,
        forces: bool = False,
    ) -> BatchSummary:
        """Run arbitrary DFTSystem list (SCF, USPP, SOC, Hybrid EXX, Phonon DFPT) across all GPUs."""
        n_total = len(systems)
        if n_total == 0:
            raise ValueError("systems must not be empty.")

        monitor = GPUTelemetryMonitor(self.gpu_ids, interval_s=self.telemetry_interval_s)
        monitor.start()
        t_start = time.perf_counter()

        # Parallel export across per-GPU exporters!
        t_exp0 = time.perf_counter()
        out_results: list[DFTResult | None] = [None] * n_total
        exported: list[ExportedSystem] = []
        sys_by_name: dict[str, DFTSystem] = {s.name: s for s in systems}
        exported_by_name: dict[str, tuple[Path, VYV1Header]] = {}
        ph_groups: dict[str, list[tuple[int, DFTSystem]]] = {}

        eligible: list[tuple[int, DFTSystem]] = []
        for idx, sys_obj in enumerate(systems):
            if sys_obj.program == "ph":
                if not sys_obj.depends_on or sys_obj.depends_on not in sys_by_name:
                    raise ValueError(
                        f"Phonon system '{sys_obj.name}' must set depends_on to a pw system in the batch."
                    )
                ph_groups.setdefault(sys_obj.depends_on, []).append((idx, sys_obj))
            elif _fast_check_pw_eligible(sys_obj):
                eligible.append((idx, sys_obj))
            else:
                raise ValueError(f"System '{sys_obj.name}' is not supported by MultiGPUTensorPool.")

        def _export_one(item: tuple[int, DFTSystem], g_idx: int) -> tuple[int, DFTSystem, Path, VYV1Header]:
            idx, sys_obj = item
            vp, hdr = self.engines[g_idx]._get_exporter().export_system(sys_obj)
            return idx, sys_obj, vp, hdr

        if eligible:
            n_exp = min(len(self.engines), len(eligible))
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_exp) as ex:
                futs = [
                    ex.submit(_export_one, item, i % n_exp)
                    for i, item in enumerate(eligible)
                ]
                for f in futs:
                    idx, sys_obj, vp, hdr = f.result()
                    if not hdr.is_supported:
                        raise ValueError(f"System '{sys_obj.name}' unsupported: {hdr.unsupported_reason}")
                    exported_by_name[sys_obj.name] = (vp, hdr)
                    exported.append(ExportedSystem(idx, sys_obj, vp, hdr))
        export_s = time.perf_counter() - t_exp0

        total_b_active = 0
        try:
            t_solve0 = time.perf_counter()
            n_gpus = len(self.engines)
            shards = shard_buckets(make_buckets(exported, max_fft_growth), n_gpus)
            pending = iter(shards)  # shared by all GPU threads: each shard goes to the next free GPU

            def _run_gpu_queue(g_idx: int) -> tuple[list[tuple[int, DFTResult]], int]:
                eng = self.engines[g_idx]
                local_out: list[tuple[int, DFTResult]] = []
                max_b_local = 0
                for b_slice in pending:
                    res_list, b_used = eng._run_vyv_files_raw(
                        [e.vyv_path for e in b_slice.entries],
                        b_slice.header,
                        [e.system.name for e in b_slice.entries],
                        batch_width=batch_width_per_gpu,
                        max_scf_iter=max_scf_iter,
                        shared_template_mode=shared_template_mode,
                        forces=forces,
                    )
                    max_b_local = max(max_b_local, b_used)
                    for e, res in zip(b_slice.entries, res_list):
                        local_out.append((e.index, res))
                return local_out, max_b_local

            if shards:
                n_workers = min(n_gpus, len(shards))
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
                    futs = [ex.submit(_run_gpu_queue, g) for g in range(n_workers)]
                    for f in futs:
                        local_out, b_loc = f.result()
                        total_b_active += b_loc
                        for orig_idx, res in local_out:
                            out_results[orig_idx] = res

            # Solve all grouped phonon DFPT systems sharded across GPUs in parallel!
            for dep_name, ph_entries in ph_groups.items():
                dep_vyv, dep_hdr = exported_by_name[dep_name]
                if dep_hdr.nspin != 1 or dep_hdr.noncolin != 0 or dep_hdr.gamma_only != 0:
                    raise ValueError(
                        f"Phonon DFPT prerequisite '{dep_name}' requires spin-unpolarized k-mesh SCF."
                    )
                q_pts: list[tuple[float, float, float]] = []
                eps_flags: list[bool] = []
                p_names: list[str] = []
                min_tr2 = 1.0e-12
                for _, ph_sys in ph_entries:
                    qv, ep, t2 = _parse_ph_input(ph_sys.input_text)
                    q_pts.append(qv)
                    eps_flags.append(ep)
                    p_names.append(ph_sys.name)
                    min_tr2 = min(min_tr2, t2)

                n_q_grp = len(ph_entries)
                n_ph_g = min(n_gpus, n_q_grp)
                base_sz, rem = divmod(n_q_grp, n_ph_g)
                ph_shards: list[tuple[int, int]] = []
                pos = 0
                for g in range(n_ph_g):
                    sz = base_sz + (1 if g < rem else 0)
                    ph_shards.append((pos, pos + sz))
                    pos += sz

                def _ph_worker(g_idx: int, lo: int, hi: int) -> tuple[int, int, list[DFTResult]]:
                    return lo, hi, self.engines[g_idx]._run_phonon_raw(
                        dep_vyv, dep_hdr, q_pts[lo:hi], eps_flags[lo:hi], p_names[lo:hi], tr2_ph=min_tr2
                    )

                with concurrent.futures.ThreadPoolExecutor(max_workers=n_ph_g) as ex:
                    futs = [ex.submit(_ph_worker, g, lo, hi) for g, (lo, hi) in enumerate(ph_shards)]
                    for f in futs:
                        lo, hi, res_sub = f.result()
                        for (orig_idx, _), res in zip(ph_entries[lo:hi], res_sub):
                            out_results[orig_idx] = res
                total_b_active = max(total_b_active, n_q_grp * 3 * dep_hdr.nat)

            solve_wall_s = time.perf_counter() - t_solve0
        finally:
            telemetry = monitor.stop()

        total_wall_s = time.perf_counter() - t_start
        final_results = [r for r in out_results if r is not None]
        n_ok = sum(1 for r in final_results if r.converged)
        sum_wall = sum(r.wall_s for r in final_results)
        return BatchSummary(
            strategy=f"multi_gpu_tensor_pool_{len(self.gpu_ids)}g_B{max(1, total_b_active)}",
            n_systems=n_total,
            n_succeeded=n_ok,
            n_failed=n_total - n_ok,
            total_wall_s=total_wall_s,
            sum_system_wall_s=sum_wall,
            effective_parallelism=sum_wall / max(solve_wall_s, 1e-6),
            max_concurrent_active=max(1, total_b_active),
            gpu_ids=list(self.gpu_ids),
            results=final_results,
            telemetry=telemetry,
            worker_boot_s=export_s,
            throughput_sys_per_s=n_total / max(total_wall_s, 1e-6),
        )
