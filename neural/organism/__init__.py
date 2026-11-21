"""Organizmi: `NaiveOrganism` (bez urođenog motornog znanja, podrazumevan u eksperimentima) i
`Organism` (stari half-center CPG; kontrola `innate_cpg`)."""
from .naive import NaiveConfig, NaiveOrganism
from .organism import Organism, OrganismConfig

__all__ = ["NaiveOrganism", "NaiveConfig", "Organism", "OrganismConfig"]
