# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""FITQ mixed-width bit allocation, VRAM/KV budgeting, and streaming sensitivity.

Modules:
  automap.py          Unified mixed-width allocator (DP + convex-hull greedy + per-expert)
  clean_dead_plan.py  Kept widths of routed experts under --clean-dead, known before the allocation
  auto_sensitivity.py Streaming layer-by-layer Fisher/KL sensitivity measurement
  memory.py           Serving VRAM, KV-cache, recurrent state, and disk size accounting
  rules.py            Canonical FITQ width ladder, pinned roles, and protection defaults
  solve.py            Exact multiple-choice knapsack (DP) and convex-hull greedy solvers
  tools/perexpert.py  Per-expert mixed-width allocation solver
"""
