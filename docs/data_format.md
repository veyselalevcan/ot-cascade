# Data format

One row is one scenario-area pair unless stated otherwise. Result folders:

| Folder | Content |
|---|---|
| `ctown` | C-Town, first labels |
| `ctown_resolved` | C-Town after the flagged scenarios were solved again |
| `net6_first_run`, `net6_resolved` | Net6 before and after the flagged scenarios were solved again |
| `richmond_labels` | Richmond with the original labels |
| `coupling` | C-Town with a third, two thirds and all of the loop pipes closed |
| `harm_definitions_<network>` | nine definitions of harm, original labels |
| `paper_checks` | larger resampling units, single-controller scenarios |
| `ten_seeds`, `without_score` | ten training seeds, with and without the rule-based score |
| `richmond_finer_steps`, `label_timestep` | Richmond with 5 min and 1 min hydraulic steps, original labels |
| `further_checks` | summary results of further checks: both controllers unseen, a second learning method, dynamics per device group, run time |
| `controller_input_checks` | summary results per controller, per dynamic input, for other groupings into areas, solver warnings and loops |
| `pressure_rule`, `pressure_rule_analyses` | summary results with the pressure rule, used for Richmond in the paper |
| `matching_step_checks` | summary results for Richmond with the pressure rule: labels and model inputs from the same 5 min or 1 min step, gain over the rule-based score, and totals of contradictory steps for three solver settings in the four most affected scenarios |

The Richmond results in the paper use the pressure rule: a junction with a pressure of 15 m or more is not counted as under-served. The rule changed 71 Richmond labels and none on C-Town and Net6. The rule is applied only in `pressure_rule`, `pressure_rule_analyses` and `matching_step_checks`. The Richmond results in all other folders use the original labels.

## Columns

| Column | Meaning |
|---|---|
| `scenario`, `change_id` | scenario, and the change it applies (one change has two start times) |
| `plc_group` | controllers changed in the scenario |
| `kind` | type of change: forced closed, forced open or shifted levels |
| `start_h` | start of the attack, hours |
| `area` | demand area |
| `affected` | 1 if the area lost supply under the main definition of harm |
| `tth_min` | time from the attack to loss of supply, minutes |
| `unmet_m3`, `customer_h` | unmet demand and affected customer-hours |
| `share80`, `share90`, `share95` | largest share of demand junctions under-served at the same time, for service levels of 80, 90 and 95% |
| `rung`, `setting`, `step` | solver setting or hydraulic step |
| `unbalanced` | 1 if EPANET reported an unbalanced time step |
| `loss_eur` | loss estimate based on assumed unit costs, not measured values |
| `l_*`, `f_*`, `g_*` | model inputs, see `naming.md` |

Prediction files (`preds_*.npz`) hold the label `y` and one array of out-of-fold predictions per model, in the row order of the feature table.

`metrics*.json`, `eval.json` and `summary.json` hold average precision, gains and 95% bootstrap intervals. The suffix `excl_unbal` marks results without flagged scenarios and `no_Z8` results without one Richmond area.
