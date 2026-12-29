# Names in the paper and in the code

| Paper | Code |
|---|---|
| Local | `local`, columns `l_*` |
| Graph | `graph`, columns `l_*` and `f_reach` |
| Graph + dynamics | `graph_dyn`, columns of graph and `g_*` |
| Rule-based (hand-made) score | `rule`, column `g_m4a` |
| Topology-only baseline | `graph_reach`, column `f_reach` |
| Fixed vulnerability-score baseline | `static_v2`, column `f_static` |
| Unseen controllers | leave-one-PLC-out, `plc_group` |
| Known devices | scenario-level split |
| Flagged scenario | `unbalanced` = 1: EPANET reported an unbalanced time step |
| Stricter solver setting | `strict`; `strict_15min` also uses a 15 min hydraulic step |
| Pressure rule (contradictory steps ignored) | `consistent`, scripts `pressure_rule*.py` |
| Original labels | `stored`, `engine` |
| Longer shortages kept as harmed | `long_kept` |
| Finer Richmond time steps | `fine_5min`, `finer_1min` |

The scenarios `RPM-1` to `RPM-3` in `otc/scenarios.py` are three worked examples of remote parameter manipulation, used by the tests.
