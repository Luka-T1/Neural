"""Svetovi čiste geometrije. Svaki svet je samo oblik prostora i klasična mehanika (trenje, gravitacija, zidovi).

Svi svetovi primaju isto telo (`neural.soma.Soma`) i ništa ne znaju o mozgu.
"""
from neural.worlds.geometric import GeometricWorld, WorldSpec, PRESETS, make_world

__all__ = ["GeometricWorld", "WorldSpec", "PRESETS", "make_world"]
