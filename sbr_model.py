"""
Simple Sequencing Batch Reactor (SBR) model.

This module provides a time-marching simulation of an SBR cycle
covering fill, react, settle, and decant phases. The model uses
Monod kinetics for substrate uptake and biomass growth with an
explicit Euler integrator. No external dependencies are required.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Iterable, List, Sequence


class SBRPhase(Enum):
    """Phases of a Sequencing Batch Reactor."""

    FILL = auto()
    REACT = auto()
    SETTLE = auto()
    DECANT = auto()


@dataclass
class SBRParameters:
    """Kinetic and operating parameters for the SBR model.

    Attributes:
        volume: Operating volume of the reactor [L].
        influent_flow: Flow rate during the fill phase [L/h].
        influent_substrate: Influent soluble substrate concentration [mg/L].
        influent_biomass: Influent biomass concentration [mg/L].
        decant_fraction: Fraction of the reactor volume removed during decant [-].
        mu_max: Maximum specific growth rate [1/h].
        ks: Half-saturation constant for substrate [mg/L].
        kla: Mass transfer coefficient for oxygen [1/h].
        do_saturation: Dissolved oxygen saturation concentration [mg/L].
        yield_coefficient: Biomass yield on substrate [mgX/mgS].
        maintenance_rate: Endogenous respiration rate [1/h].
        oxygen_per_substrate: Oxygen required per unit substrate oxidized [mgO2/mgS].
    """

    volume: float = 1_000.0
    influent_flow: float = 100.0
    influent_substrate: float = 300.0
    influent_biomass: float = 0.0
    decant_fraction: float = 0.5
    mu_max: float = 0.8
    ks: float = 20.0
    kla: float = 30.0
    do_saturation: float = 8.0
    yield_coefficient: float = 0.65
    maintenance_rate: float = 0.02
    oxygen_per_substrate: float = 1.42


@dataclass
class SBRState:
    """Concentrations within the reactor."""

    substrate: float  # mg/L
    biomass: float  # mg/L
    dissolved_oxygen: float  # mg/L


@dataclass
class PhaseStep:
    """Configuration of a single SBR phase segment."""

    phase: SBRPhase
    duration: float  # hours
    aerated: bool = False


def monod_growth_rate(state: SBRState, params: SBRParameters, aerated: bool) -> float:
    """Calculate specific growth rate based on Monod kinetics."""

    if not aerated:
        return 0.0

    oxygen_term = state.dissolved_oxygen / (1e-6 + state.dissolved_oxygen)
    substrate_term = state.substrate / (params.ks + state.substrate)
    return params.mu_max * substrate_term * oxygen_term


def update_dissolved_oxygen(state: SBRState, params: SBRParameters, aerated: bool, reaction_oxygen: float, dt: float) -> float:
    """Update dissolved oxygen with optional aeration and biological demand."""

    kla = params.kla if aerated else 0.0
    transfer = kla * (params.do_saturation - state.dissolved_oxygen)
    return max(state.dissolved_oxygen + dt * (transfer - reaction_oxygen), 0.0)


def mix_influent(state: SBRState, params: SBRParameters, dt: float) -> SBRState:
    """Apply fill flow and mix concentrations."""

    q = params.influent_flow
    delta_v = q * dt
    new_volume = params.volume + delta_v

    def mix(existing: float, influent: float) -> float:
        return (existing * params.volume + influent * delta_v) / new_volume

    mixed_state = SBRState(
        substrate=mix(state.substrate, params.influent_substrate),
        biomass=mix(state.biomass, params.influent_biomass),
        dissolved_oxygen=mix(state.dissolved_oxygen, params.do_saturation),
    )
    params.volume = new_volume
    return mixed_state


def decant(state: SBRState, params: SBRParameters) -> SBRState:
    """Remove a fraction of the reactor volume, maintaining concentrations."""

    params.volume *= 1.0 - params.decant_fraction
    return state


def step_state(state: SBRState, params: SBRParameters, step: PhaseStep, dt: float) -> SBRState:
    """Advance the reactor state by one time step."""

    if step.phase == SBRPhase.FILL:
        return mix_influent(state, params, dt)

    mu = monod_growth_rate(state, params, step.aerated)
    substrate_uptake = mu / max(params.yield_coefficient, 1e-6) * state.biomass
    respiration = params.maintenance_rate * state.biomass
    oxygen_demand = (substrate_uptake * params.oxygen_per_substrate + respiration)

    new_substrate = max(state.substrate - dt * substrate_uptake, 0.0)
    new_biomass = max(state.biomass + dt * (mu * state.biomass - respiration), 0.0)
    new_do = update_dissolved_oxygen(state, params, step.aerated, oxygen_demand * dt, dt)

    return SBRState(substrate=new_substrate, biomass=new_biomass, dissolved_oxygen=new_do)


def run_cycle(initial_state: SBRState, params: SBRParameters, schedule: Sequence[PhaseStep], dt: float = 0.01) -> List[SBRState]:
    """Run a single SBR cycle and return a time series of states.

    Args:
        initial_state: State at the start of the cycle.
        params: Model parameters. Volume may be modified by the simulation.
        schedule: Sequence of PhaseStep items describing the cycle.
        dt: Integration step size [h]. Smaller values improve stability.
    """

    history: List[SBRState] = [initial_state]
    state = initial_state

    for step in schedule:
        steps = max(int(step.duration / dt), 1)
        for _ in range(steps):
            state = step_state(state, params, step, dt)
            history.append(state)

        if step.phase == SBRPhase.DECANT:
            state = decant(state, params)
            history.append(state)

    return history


def default_schedule() -> List[PhaseStep]:
    """Provide a typical SBR schedule."""

    return [
        PhaseStep(SBRPhase.FILL, duration=0.5, aerated=False),
        PhaseStep(SBRPhase.REACT, duration=4.0, aerated=True),
        PhaseStep(SBRPhase.SETTLE, duration=1.0, aerated=False),
        PhaseStep(SBRPhase.DECANT, duration=0.25, aerated=False),
    ]


def summarize(history: Iterable[SBRState]) -> str:
    """Create a human-readable summary for quick inspection."""

    end_state = list(history)[-1]
    return (
        f"End of cycle concentrations:\n"
        f"  Substrate: {end_state.substrate:.2f} mg/L\n"
        f"  Biomass: {end_state.biomass:.2f} mg/L\n"
        f"  Dissolved oxygen: {end_state.dissolved_oxygen:.2f} mg/L\n"
    )


if __name__ == "__main__":
    params = SBRParameters()
    start = SBRState(substrate=50.0, biomass=2_000.0, dissolved_oxygen=2.0)
    history = run_cycle(start, params, default_schedule(), dt=0.01)
    print(summarize(history))
