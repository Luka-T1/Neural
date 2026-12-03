"""Organizmi: `Brain` (mozak novorođenčeta sa ljudskim komponentama, eksperiment `dimension_life`),
`NaiveOrganism` (prethodna verzija bez urođenog motornog znanja) i `Organism` (stari half-center CPG; kontrola `innate_cpg`)."""
from .brain import Brain, BrainConfig, COMPONENTS as BRAIN_COMPONENTS
from .naive import NaiveConfig, NaiveOrganism
from .organism import Organism, OrganismConfig

__all__ = ["Brain", "BrainConfig", "BRAIN_COMPONENTS", "NaiveOrganism", "NaiveConfig", "Organism", "OrganismConfig"]
