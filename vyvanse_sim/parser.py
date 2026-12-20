"""Parsers for Quantum ESPRESSO pw.x and ph.x outputs."""

from __future__ import annotations

import re

from vyvanse_sim.types import DFTResult, ProgramKind

RY_EV: float = 13.605693122994

OOM_PATTERNS: tuple[str, ...] = (
    "out of memory",
    "cudaErrorMemoryAllocation",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUFFT_ALLOC_FAILED",
    "CUSOLVER_STATUS_ALLOC_FAILED",
    "Failed to allocate",
    "Cannot allocate memory",
)


def parse_qe_duration(raw: str | None) -> float | None:
    """Convert QE wall-clock strings like '1m24.42s', '2h 3m', or '3.42s' to seconds."""
    if not raw:
        return None
    s = raw.strip()
    total = 0.0
    matched = False
    for unit, mult in (("h", 3600.0), ("m", 60.0), ("s", 1.0)):
        m = re.search(rf"(\d+(?:\.\d+)?)\s*{unit}", s)
        if m:
            total += float(m.group(1)) * mult
            matched = True
    return round(total, 4) if matched else None


def detect_oom(text: str) -> bool:
    """Return True if output/stderr indicates a CUDA or host OOM failure."""
    lower = text.lower()
    return any(pat.lower() in lower for pat in OOM_PATTERNS)


def parse_qe_output(
    text: str,
    *,
    name: str,
    program: ProgramKind,
    returncode: int,
    wall_s: float,
    out_path: str = "",
    timed_out: bool = False,
) -> DFTResult:
    """Parse pw.x or ph.x stdout/stderr into a typed DFTResult."""
    job_done = "JOB DONE." in text
    oom = detect_oom(text)

    free_energy_ry: float | None = None
    free_energy_ev: float | None = None
    fermi_ev: float | None = None
    scf_iters: int | None = None
    total_mag: list[float] | None = None
    abs_mag: float | None = None
    nk_ibz: int | None = None
    eps_inf: float | None = None
    freqs_cm1: list[float] | None = None

    e_matches = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", text)
    if e_matches:
        free_energy_ry = float(e_matches[-1])
        free_energy_ev = free_energy_ry * RY_EV

    m_fermi = re.search(r"the Fermi energy is\s+([+-]?\d+\.\d+)\s+ev", text, re.IGNORECASE)
    if m_fermi:
        fermi_ev = float(m_fermi.group(1))

    m_conv = re.search(r"convergence has been achieved in\s+(\d+)\s+iterations", text)
    if m_conv:
        scf_iters = int(m_conv.group(1))
    else:
        iter_hits = re.findall(r"iteration #\s+\d+", text)
        if iter_hits:
            scf_iters = len(iter_hits)

    mags = re.findall(
        r"total magnetization\s+=\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)",
        text,
    )
    if mags:
        total_mag = [float(x) for x in mags[-1]]
    else:
        col_mags = re.findall(
            r"total magnetization\s+=\s+([+-]?\d+\.\d+)\s+Bohr mag/cell",
            text,
        )
        if col_mags:
            total_mag = [0.0, 0.0, float(col_mags[-1])]

    absm = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", text)
    if absm:
        abs_mag = float(absm[-1])

    m_nk = re.search(r"number of k points=\s*(\d+)", text)
    if m_nk:
        nk_ibz = int(m_nk.group(1))

    if program == "ph":
        m_eps = re.search(
            r"Dielectric constant in cartesian axis\s*\n\s*\(\s*([+-]?\d+\.\d+)",
            text,
        )
        if m_eps:
            eps_inf = float(m_eps.group(1))
        freq_hits = re.findall(
            r"freq\s*\(\s*\d+\)\s*=\s*[+-]?\d+\.\d+\s*\[THz\]\s*=\s*([+-]?\d+\.\d+)\s*\[cm-1\]",
            text,
        )
        if freq_hits:
            freqs_cm1 = [float(x) for x in freq_hits]

    clocks: dict[str, dict[str, float | int]] = {}
    for line in text.splitlines():
        mc = re.match(
            r"^\s*([A-Za-z0-9_:\-]+)\s*:\s*([0-9.hms ]+?)CPU\s+([0-9.hms ]+?)WALL(?:\s+\(\s*(\d+)\s+calls\))?",
            line,
        )
        if mc:
            cpu_s = parse_qe_duration(mc.group(2))
            w_s = parse_qe_duration(mc.group(3))
            if cpu_s is not None and w_s is not None:
                clocks[mc.group(1)] = {
                    "cpu_s": cpu_s,
                    "wall_s": w_s,
                    "calls": int(mc.group(4)) if mc.group(4) else 1,
                }

    qe_wall_s: float | None = None
    clock_key = "PHONON" if program == "ph" else "PWSCF"
    if clock_key in clocks:
        qe_wall_s = float(clocks[clock_key]["wall_s"])
    elif "PH" in clocks:
        qe_wall_s = float(clocks["PH"]["wall_s"])

    exxinit_wall_s = float(clocks["exxinit"]["wall_s"]) if "exxinit" in clocks else None
    vexx_wall_s = float(clocks["vexx"]["wall_s"]) if "vexx" in clocks else None

    if program == "ph":
        converged = job_done and (returncode == 0) and (freqs_cm1 is not None or eps_inf is not None)
    else:
        is_exx = "EXX" in text and "input_dft" in text.lower() or "EXX self-consistency" in text
        if is_exx:
            converged = ("EXX self-consistency reached" in text) and job_done and (returncode == 0)
        else:
            converged = (
                ("convergence has been achieved" in text)
                and job_done
                and (returncode == 0)
            )

    err_msg = ""
    if not converged:
        if timed_out:
            err_msg = "Timed out"
        elif oom:
            err_msg = "GPU/Host Out-Of-Memory detected"
        else:
            m_err = re.search(r"Error in routine.*?(?:\n.*?){0,3}", text)
            if m_err:
                err_msg = m_err.group(0).strip()
            elif returncode != 0:
                err_msg = f"Exited with return code {returncode}"
            else:
                err_msg = "SCF/PH did not reach convergence"

    return DFTResult(
        name=name,
        program=program,
        converged=converged,
        job_done=job_done,
        returncode=returncode,
        wall_s=round(wall_s, 4),
        qe_wall_s=qe_wall_s,
        free_energy_ry=free_energy_ry,
        free_energy_ev=free_energy_ev,
        fermi_ev=fermi_ev,
        scf_iters=scf_iters,
        total_mag_mub=total_mag,
        abs_mag_mub=abs_mag,
        nk_ibz=nk_ibz,
        exxinit_wall_s=exxinit_wall_s,
        vexx_wall_s=vexx_wall_s,
        eps_inf=eps_inf,
        freqs_cm1=freqs_cm1,
        oom_detected=oom,
        timed_out=timed_out,
        out_path=out_path,
        error_message=err_msg,
        clocks=clocks,
    )
