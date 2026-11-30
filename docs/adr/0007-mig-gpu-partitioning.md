# 0007. Partition the single GPU with MIG

- **Status:** Proposed (to be studied)
- **Date:** 2026-11-30

## Context

vLLM and the CTC server share one RTX PRO 6000 Blackwell Server Edition ([0004](0004-target-hardware-rtx-pro-6000-blackwell.md)). Today vLLM takes about 90 of 98 GB, and both processes compete for memory and streaming multiprocessors (SMs).

## Decision

Partition the GPU with Multi-Instance GPU (MIG) so vLLM and the CTC engines run in separate, hardware-isolated instances.

## Consequences

- MIG slices are fixed: `1g.24gb`, `2g.48gb` and `4g.96gb`, at most 4 instances. Each slice gets the same fraction of SMs and memory bandwidth as of memory, not only memory.
- An 80 GB / 15 GB split is not possible. Possible layouts: 4 × `1g.24gb`, 2 × `2g.48gb`, `2g.48gb` + 2 × `1g.24gb`, or 1 × `4g.96gb`. Under MIG, vLLM gets at most 48 GB and half the SMs; the three CTC models fit in one `1g.24gb` slice.
- A process cannot span instances, so vLLM must fit its weights and KV cache in its slice.
- Enabling MIG needs host admin rights and a GPU reset. Cloud Run documents no MIG support; GKE, Compute Engine G4 VMs and EC2 instances where we have root can enable it.
- Alternative without MIG: cap vLLM with `gpu_memory_utilization` (e.g. about 80 GB) and run the CTC engines in the remaining memory. Memory is split as wanted, but compute is time-sliced between processes (or shared through CUDA MPS) with no isolation.
- To decide: whether vLLM's model and throughput fit in 48 GB, which platform runs production, and the CTC latency under each option.
