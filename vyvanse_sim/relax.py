"""Fixed-cell batched relaxation: each step is one tensor-batched SCF + forces over every unfinished system."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Sequence

from vyvanse_sim.tensor_batcher import TensorBatchedDFT, read_vyv1_tau
from vyvanse_sim.types import DFTResult, DFTSystem

TRUST_INI_BOHR = 0.5
TRUST_MAX_BOHR = 0.8
UPHILL_RY = 1.0e-7


@dataclass
class _Relaxing:
    system: DFTSystem
    labels: list[str]
    free: list[bool]  # [3 * nat]
    alat: float
    pos: list[float]  # [3 * nat] bohr, cartesian
    forc_thr: float
    etot_thr: float
    max_steps: int
    h_inv: list[list[float]]  # inverse Hessian, bohr^2 / Ry
    e_prev: float | None = None
    f_prev: list[float] = field(default_factory=list)
    pos_prev: list[float] = field(default_factory=list)
    step: list[float] = field(default_factory=list)
    n_steps: int = 0
    scf_iters: int = 0
    wall_s: float = 0.0
    result: DFTResult | None = None


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _identity(n: int) -> list[list[float]]:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _deck_setting(text: str, name: str, default: float) -> float:
    m = re.search(rf"\b{name}\s*=\s*([-+0-9.dDeE]+)", re.sub(r"!.*", "", text), re.IGNORECASE)
    return float(m.group(1).lower().replace("d", "e")) if m else default


def _position_block(text: str, nat: int) -> re.Match[str]:
    m = re.search(rf"^[ \t]*ATOMIC_POSITIONS[^\n]*\n((?:[^\n]*\S[^\n]*(?:\n|$)){{{nat}}})", text, re.MULTILINE | re.IGNORECASE)
    if m is None:
        raise ValueError(f"ATOMIC_POSITIONS with {nat} atoms not found in the input deck.")
    return m


def _scf_deck(text: str) -> str:
    return re.sub(r"(calculation\s*=\s*)['\"]relax['\"]", r"\1'scf'", text, flags=re.IGNORECASE)


def _deck_at(st: _Relaxing) -> str:
    lines = [
        f"  {label} " + " ".join(f"{x / st.alat:.12f}" for x in st.pos[3 * na : 3 * na + 3])
        for na, label in enumerate(st.labels)
    ]
    text = _scf_deck(st.system.input_text)
    m = _position_block(text, len(st.labels))
    return text[: m.start()] + "ATOMIC_POSITIONS (alat)\n" + "\n".join(lines) + "\n" + text[m.end() :]


def _advance(st: _Relaxing, energy: float, forces: Sequence[float]) -> bool:
    """One BFGS step from the forces at `st.pos`. Returns True when the structure is converged."""
    f = [x if free else 0.0 for x, free in zip(forces, st.free)]
    first = st.e_prev is None
    if max(abs(x) for x in f) < st.forc_thr and (first or abs(energy - st.e_prev) < st.etot_thr):
        return True
    if not first and energy > st.e_prev + UPHILL_RY:
        st.step = [0.5 * d for d in st.step]
        st.h_inv = _identity(len(f))
        st.pos = [p + d for p, d in zip(st.pos_prev, st.step)]
        return False
    if not first:
        s = [a - b for a, b in zip(st.pos, st.pos_prev)]
        y = [a - b for a, b in zip(st.f_prev, f)]
        sy = _dot(s, y)
        if sy > 1.0e-10:
            hy = [_dot(row, y) for row in st.h_inv]
            c = (sy + _dot(y, hy)) / (sy * sy)
            for i, row in enumerate(st.h_inv):
                for j in range(len(row)):
                    row[j] += c * s[i] * s[j] - (hy[i] * s[j] + s[i] * hy[j]) / sy
    step = [_dot(row, f) for row in st.h_inv]
    norm = math.sqrt(_dot(step, step))
    trust = TRUST_INI_BOHR if first else TRUST_MAX_BOHR
    if norm > trust:
        step = [d * trust / norm for d in step]
    st.pos_prev, st.e_prev, st.f_prev, st.step = st.pos, energy, f, step
    st.pos = [p + d for p, d in zip(st.pos, step)]
    return False


def run_relax_batch(
    systems: Sequence[DFTSystem],
    engine: TensorBatchedDFT,
    *,
    batch_width: int | None = None,
    max_scf_iter: int = 100,
) -> list[DFTResult]:
    """Relax atomic positions (fixed cell) of `calculation = 'relax'` decks with batched SCF + forces.

    Honors `forc_conv_thr`, `etot_conv_thr`, `nstep` and the `if_pos` flags of each deck. The optimizer is
    a trust-radius BFGS in cartesian coordinates, so the path differs from pw.x; the minimum does not.
    """
    exporter = engine._get_exporter()
    states: list[_Relaxing] = []
    for system in systems:
        vyv_path, header = exporter.export_system(replace(system, input_text=_scf_deck(system.input_text)))
        rows = [ln.split() for ln in _position_block(system.input_text, header.nat).group(1).splitlines()]
        states.append(
            _Relaxing(
                system=system,
                labels=[r[0] for r in rows],
                free=[flag != "0" for r in rows for flag in (r[4:7] if len(r) >= 7 else ["1"] * 3)],
                alat=header.alat,
                pos=[x * header.alat for x in read_vyv1_tau(vyv_path, header)],
                forc_thr=_deck_setting(system.input_text, "forc_conv_thr", 1.0e-3),
                etot_thr=_deck_setting(system.input_text, "etot_conv_thr", 1.0e-4),
                max_steps=int(_deck_setting(system.input_text, "nstep", 50)),
                h_inv=_identity(3 * header.nat),
            )
        )

    while active := [st for st in states if st.result is None]:
        decks = [replace(st.system, input_text=_deck_at(st)) for st in active]
        results = engine.run_systems(decks, batch_width=batch_width, max_scf_iter=max_scf_iter, forces=True).results
        for st, deck, res in zip(active, decks, results):
            exporter.discard(deck)
            st.n_steps += 1
            st.scf_iters += res.scf_iters or 0
            st.wall_s += res.wall_s
            pos_alat = [[x / st.alat for x in st.pos[3 * na : 3 * na + 3]] for na in range(len(st.labels))]
            assert res.free_energy_ry is not None and res.forces_ry_bohr is not None
            done = res.converged and _advance(st, res.free_energy_ry, [x for atom in res.forces_ry_bohr for x in atom])
            if done or not res.converged or st.n_steps >= st.max_steps:
                st.result = replace(
                    res, converged=done, returncode=0 if done else 1, positions_alat=pos_alat,
                    relax_steps=st.n_steps, scf_iters=st.scf_iters, wall_s=st.wall_s,
                )
    return [st.result for st in states if st.result is not None]
