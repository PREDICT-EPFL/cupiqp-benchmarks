"""Vendored chain-of-masses OCP problem definition.

Copied verbatim from the cupiqp repo's ``examples/chain_mass_ocp/`` so this
benchmark repo has no dependency on the cupiqp examples being importable.
"""
from .chain_mass_ocp_problem import ChainMassOCPProblem

__all__ = ["ChainMassOCPProblem"]
