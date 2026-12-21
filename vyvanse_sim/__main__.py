"""CLI entry point for Quantum-VYVANSE tensor-batched GPU DFT."""

from __future__ import annotations

from vyvanse_sim.gpu import discover_gpus


def main() -> None:
    gpus = discover_gpus()
    print(f"Quantum-VYVANSE Tensor-Batched DFT Engine ({len(gpus)} GPU(s) detected)")
    for g in gpus:
        print(f"  GPU {g.index}: {g.name} ({g.total_vram_mb} MiB total, {g.free_vram_mb} MiB free)")


if __name__ == "__main__":
    main()
