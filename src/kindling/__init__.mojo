"""Deterministic synthetic tabular inputs for numerical workloads."""
from .grid import Sampler, Grid
from .table import Column, Table, shuffle_rows
from .suite import Workload, suite
