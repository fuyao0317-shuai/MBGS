# MBGS

This repository contains a lightweight Python model of a Sequencing Batch Reactor (SBR).
The model simulates fill, react, settle, and decant phases with simple Monod kinetics
for substrate uptake, biomass growth, and oxygen transfer.

## Running a sample cycle

```bash
python sbr_model.py
```

The script prints a summary of effluent concentrations after completing one SBR cycle.
You can also import `run_cycle` and `SBRParameters` to create custom schedules and
starting conditions in your own notebooks or scripts.
