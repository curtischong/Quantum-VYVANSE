#!/usr/bin/env python3
"""Head-to-head benchmark & exact parity verification for noncollinear+SOC GPU EXX (HSE06+SOC)."""
import json, os, re, shutil, subprocess, sys, threading, time
from pathlib import Path

def poll_vram(stop_ev, peak_box):
    while not stop_ev.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL
            )
            vals = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
            if vals:
                tot = sum(vals)
                if tot > peak_box[0]:
                    peak_box[0] = tot
        except Exception:
            pass
        time.sleep(0.1)

def run_pw(pw_bin, inp_text, wdir, env_extra=None, timeout_s=600):
    wdir = Path(wdir)
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True)
    (wdir / "out").mkdir()
    (wdir / "pw.in").write_text(inp_text)
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    if env_extra:
        env.update(env_extra)
    peak = [0]
    stop = threading.Event()
    t = threading.Thread(target=poll_vram, args=(stop, peak), daemon=True)
    t.start()
    t0 = time.perf_counter()
    timed_out = False
    try:
        with open(wdir / "pw.out", "w") as fout:
            proc = subprocess.run(
                ["mpirun", "--allow-run-as-root", "-np", "1", pw_bin, "-i", "pw.in"],
                cwd=str(wdir), env=env, stdout=fout, stderr=subprocess.STDOUT, timeout=timeout_s
            )
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        rc = -9
        subprocess.run(["pkill", "-9", "pw.x"], stderr=subprocess.DEVNULL)
    dt = time.perf_counter() - t0
    stop.set()
    t.join(timeout=1.0)
    txt = (wdir / "pw.out").read_text(errors="replace")
    m_e = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    m_w = re.findall(r"PWSCF\s*:\s*([0-9.hms ]+)CPU\s+([0-9.hms ]+)WALL", txt)
    m_v = re.findall(r"vexx\s*:\s*([0-9.hms ]+)CPU\s+([0-9.hms ]+)WALL", txt)
    m_i = re.findall(r"exxinit\s*:\s*([0-9.hms ]+)CPU\s+([0-9.hms ]+)WALL", txt)
    m_mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)", txt)
    m_ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    iters = len(re.findall(r"iteration #\s+\d+", txt))
    banners = [ln.strip() for ln in txt.splitlines() if "EXX-GPU:" in ln][:4]
    return dict(
        rc=rc, timed_out=timed_out, wall_s=round(dt, 3),
        qe_wall=m_w[-1][1].strip() if m_w else None,
        exxinit_wall=m_i[-1][1].strip() if m_i else None,
        vexx_wall=m_v[-1][1].strip() if m_v else None,
        scf_iters=iters,
        energy_Ry=float(m_e[-1]) if m_e else None,
        tot_mag=[float(x) for x in m_mt[-1]] if m_mt else None,
        abs_mag=float(m_ma[-1]) if m_ma else None,
        converged=("EXX self-consistency reached" in txt),
        peak_vram_MiB=peak[0],
        banners=banners,
    )

CASES = {
    "si_hse_soc_4k": """&CONTROL
  calculation = 'scf', prefix = 'si_soc4', outdir = './out',
  pseudo_dir = '/opt/qe-unified/pseudo', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,
  ecutwfc = 50.0, ecutrho = 200.0, noncolin = .true., lspinorb = .true.,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 2, occupations = 'fixed',
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.7,
/
ATOMIC_SPECIES
  Si 28.0855 Si_r.upf
ATOMIC_POSITIONS alat
  Si 0.00 0.00 0.00
  Si 0.25 0.25 0.25
K_POINTS automatic
  4 4 4 0 0 0
""",
    "si_hse_soc_6k": """&CONTROL
  calculation = 'scf', prefix = 'si_soc6', outdir = './out',
  pseudo_dir = '/opt/qe-unified/pseudo', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.261213, nat = 2, ntyp = 1,
  ecutwfc = 50.0, ecutrho = 200.0, noncolin = .true., lspinorb = .true.,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 2, occupations = 'fixed',
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.7,
/
ATOMIC_SPECIES
  Si 28.0855 Si_r.upf
ATOMIC_POSITIONS alat
  Si 0.00 0.00 0.00
  Si 0.25 0.25 0.25
K_POINTS automatic
  6 6 6 0 0 0
""",
    "mos2_1l_hse_soc": """&CONTROL
  calculation = 'scf', prefix = 'mos2_soc', outdir = './out',
  pseudo_dir = '/opt/qe-unified/pseudo', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 4, celldm(1) = 6.017, celldm(3) = 4.40, nat = 3, ntyp = 2,
  ecutwfc = 50.0, ecutrho = 200.0, noncolin = .true., lspinorb = .true.,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 1, occupations = 'fixed',
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.5,
/
ATOMIC_SPECIES
  Mo 95.95 Mo-PBE.upf
  S  32.06 S-PBE.upf
ATOMIC_POSITIONS crystal
  Mo 0.3333333333 0.6666666667 0.5000000000
  S  0.6666666667 0.3333333333 0.3885000000
  S  0.6666666667 0.3333333333 0.6115000000
K_POINTS automatic
  6 6 1 0 0 0
""",
    "au_hse_soc_4k": """&CONTROL
  calculation = 'scf', prefix = 'au_soc', outdir = './out',
  pseudo_dir = '/opt/qe-unified/pseudo', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 2, celldm(1) = 7.71, nat = 1, ntyp = 1,
  ecutwfc = 60.0, ecutrho = 240.0, noncolin = .true., lspinorb = .true.,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 2,
  occupations = 'smearing', smearing = 'mv', degauss = 0.01,
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.5,
/
ATOMIC_SPECIES
  Au 196.96657 Au_ONCV_PBE_FR_.upf
ATOMIC_POSITIONS alat
  Au 0.00 0.00 0.00
K_POINTS automatic
  4 4 4 0 0 0
""",
    "co_hse_soc_mag": """&CONTROL
  calculation = 'scf', prefix = 'co_soc_mag', outdir = './out',
  pseudo_dir = '/workspace/pseudos', disk_io = 'none', verbosity = 'low',
/
&SYSTEM
  ibrav = 0, nat = 2, ntyp = 1,
  ecutwfc = 60.0, ecutrho = 240.0, nbnd = 40,
  noncolin = .true., lspinorb = .true.,
  starting_magnetization(1) = 0.40, angle1(1) = 0.0, angle2(1) = 0.0,
  input_dft = 'hse', nqx1 = 2, nqx2 = 2, nqx3 = 1,
  occupations = 'smearing', smearing = 'fd', degauss = 0.005,
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.25, electron_maxstep = 100,
/
ATOMIC_SPECIES
  Co 58.93319 Co.upf
CELL_PARAMETERS bohr
  4.737732372211417  0.000000000000000  0.000000000000000
 -2.368866186105709  4.102996591321452  0.000000000000000
  0.000000000000000  0.000000000000000  7.690240459079092
ATOMIC_POSITIONS crystal
  Co 0.333333333333333 0.666666666666667 0.25
  Co 0.666666666666667 0.333333333333333 0.75
K_POINTS automatic
  4 4 2 0 0 0
""",
}

REPO_ROOT = Path(__file__).resolve().parent.parent
VYVANSE_PW = os.environ.get("QE_PW_BIN", "/opt/qe-vyvanse/bin/pw.x")
UPSTREAM_PW = os.environ.get("QE_UPSTREAM_BIN", "/opt/qe-upstream/bin/pw.x")
WORK_BASE = Path(os.environ.get("QE_WORK_DIR", str(REPO_ROOT / "work" / "nc_exx_bench")))

mode = sys.argv[1] if len(sys.argv) > 1 else "vyvanse"
out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else (REPO_ROOT / "results" / "nc_exx_soc_bench.json")
RES = json.loads(out_path.read_text()) if out_path.exists() else {}

for cname, inp in CASES.items():
    RES.setdefault(cname, {})
    if mode in ("vyvanse", "unified_only"):
        runs = [("quantum_vyvanse_fp64", VYVANSE_PW, {}), ("quantum_vyvanse_sp1", VYVANSE_PW, {"QE_EXX_SP": "1"})]
    elif mode in ("upstream", "oracles"):
        runs = [("upstream_qe76", UPSTREAM_PW, {})]
    else:
        raise ValueError(mode)
    for tag, binp, envx in runs:
        r = run_pw(binp, inp, str(WORK_BASE / f"{cname}_{tag}"), envx, timeout_s=360)
        RES[cname][tag] = r
        rc, to, w, qw, iw, vw, it, e, vr, mt, ma = (
            r["rc"], r["timed_out"], r["wall_s"], r["qe_wall"], r["exxinit_wall"], r["vexx_wall"],
            r["scf_iters"], r["energy_Ry"], r["peak_vram_MiB"], r["tot_mag"], r["abs_mag"]
        )
        print(f"[{cname}/{tag}] rc={rc} to={to} wall={w}s qe={qw} init={iw} vexx={vw} it={it} E={e} mag={mt}/{ma} vram={vr} MiB", flush=True)
        out_path.write_text(json.dumps(RES, indent=2) + "\n")

print("Wrote", out_path)
