# OT-Cascade: water network attack impact

Code and result tables for the study "Which Areas Lose Water After a Cyberattack? The Value of the Network Graph and Dynamics".

![Three panels. 1: map of the C-Town water network as a graph. The attacked controller PLC5 stops its pumps, and areas DMA4 and DMA5 run short of water after 2 h 45 min and 5 h 35 min. 2: predicted risk for the two areas is 4% with local data, 21 to 22% with the graph, and 85% with graph and dynamics; the other three areas stay supplied. 3: average precision from local data to graph and dynamics rises from 0.42 to 0.96 on C-Town, 0.88 to 0.96 on Net6 and 0.74 to 0.81 on Richmond.](figures/summary.png)

Panels 1 and 2 show one example scenario; panel 3 shows the results over all scenarios.

## The study in brief

If an attacker changes the pump settings of a controller (PLC), which areas of a water network lose supply? We simulated 1,728 attack scenarios on three networks (C-Town, Net6 and Richmond) and trained the same random forest on three information sets:

| Information set | Content |
|---|---|
| Local | data from the changed device |
| Graph | local data and the network graph |
| Graph + dynamics | the above, source flows, spare pumping capacity, storage and a rule-based risk score |

Every controller was tested with its own scenarios left out of training. Average precision (AP) for unseen controllers:

| Network | Local | Graph | Graph + dynamics |
|---|---|---|---|
| C-Town | 0.424 | 0.723 | 0.959 |
| Net6 | 0.883 | 0.933 | 0.963 |
| Richmond | 0.742 | 0.791 | 0.807 |

The graph alone improved on local data on all three networks.

The Richmond values use a pressure rule. In some steps the simulator reported a shortage at junctions with enough pressure for full supply. These steps are ignored, which removed 71 of the 349 harmed scenario-area pairs. The rule changed no label on C-Town and Net6.

Limits: in the main results, the second controller of a two-controller scenario could appear in training. With both controllers left out, the gain over local data remained on Net6 but was not confirmed on Richmond, where the graph alone did worse than local data. C-Town was not part of that test. With one controller, the full gain was uncertain on Richmond. The extra gain of dynamics over the graph was not confirmed on Richmond, and a second learning method did not confirm it on Net6. The Richmond gain over local data was not confirmed with a 5 min time step or when whole controller groups were resampled. Operator response was not studied.

## Repository layout

| Path | Content |
|---|---|
| `otc/` | simulation engine, control logic, scenario generation and features |
| `analysis/` | scripts that produce the labels, models, tables and figure |
| `results/` | summary tables of the study (metrics, intervals, verdicts) |
| `data/` | C-Town model and controller assignments; see `data/README.md` for the other networks |
| `figures/` | the figure shown above |
| `docs/data_format.md` | files and columns |
| `docs/naming.md` | terms of the paper and their names in the code |
| `tests/` | tests of the simulation engine |

## Installation

Python 3.13 on a CPU is enough. The study ran on Windows 10 with 8 GB of memory.

```
python -m venv .venv
.venv\Scripts\activate          (Linux, macOS: source .venv/bin/activate)
pip install -r requirements.txt
python analysis/fetch_networks.py
```

The last command copies Net6 from the installed WNTR package and checks the hashes of all network files.

## Tests

```
python -m pytest tests
```

## Reproducing the numbers

Run the scripts from the repository root. They write to `results/`, so commit or copy the shipped tables first if you want to compare. Simulating all Net6 scenarios is the longest step. On the study laptop, `paper_checks.py` and `paper_checks_resolved.py` took about five minutes each for C-Town.

| Step | C-Town | Net6 |
|---|---|---|
| Simulate the scenarios | `generate_scenarios.py` | `generate_scenarios.py --case net6` |
| Solve flagged scenarios again | `ctown_resolve.py`, then `--apply` | `net6_resolve.py`, `net6_resolve_compare.py`, `net6_resolve_labels.py` |
| Features, models, metrics | `evaluate_feature_sets.py` | `evaluate_feature_sets.py results/net6_first_run --labels=results/net6_resolved` |
| Without flagged scenarios | | the same with `--exclude-unbalanced` |
| Nine definitions of harm | `harm_definition_labels.py --case ctown`, `harm_definition_eval.py --case ctown` | the same with `--case net6` |

`ctown_resolve.py` needs the labels of the harm-definition step. For Richmond, place the network file as described in `data/README.md`, then run `richmond_labels.py` and `evaluate_feature_sets.py results/richmond_labels`.

Further analyses:

| Paper | Script |
|---|---|
| Loops removed from C-Town | `generate_scenarios.py --closed-frac 0.33` (0.67, 1.0), `evaluate_feature_sets.py results/coupling/c033`, `summarize_coupling.py` |
| Larger resampling units, single-controller scenarios | `paper_checks.py`, `paper_checks_resolved.py` |
| Gain of the graph without dynamics | `graph_only_gains.py` (reads the predictions of the steps above) |
| Ten training seeds | `ten_seeds.py`, `single_plc.py` |
| Training without the rule-based score | `without_score.py` |
| Richmond with finer time steps | `richmond_finer_steps.py`, `label_timestep.py` |
| Both controllers left out, second learning method, dynamics per device group, run time, top-ranked areas | `further_checks.py` (run `reproduce`, `both net6,richmond`, `boosting`, `groups`, `runtime`, then `summary`; reads the predictions of the steps above) |
| Results per controller and per dynamic input, solver warnings, loops, other groupings into areas | `controller_input_checks.py` |
| Pressure rule: count of affected labels on each network | `pressure_rule_scan.py` |
| Pressure rule: Richmond labels, main results, ten seeds, definitions of harm | `pressure_rule.py` (`labels`, `evaluate`, `summary`) |
| Pressure rule: the other Richmond analyses | `pressure_rule_analyses.py`, `pressure_rule_extra.py`, `pressure_rule_small_checks.py` |
| Richmond at 5 and 1 min with labels and model inputs from the same step, gain over the rule-based score, cause of the contradictory steps | `matching_step_checks.py` (`rule`, `baselines`, `steps`, `summary`, `contradiction`) |
| Figures | `fig_summary.py` (figure above), `fig_overview.py`, `fig_gains.py` |

`single_plc.py` skips a network whose per-scenario files are missing. Each script describes its options at the top of the file. Decision rules in the scripts were written down before the corresponding run. They were not registered publicly. Analyses chosen after the main results are marked as such.

## Data availability

Dataset on Zenodo: [When Water Controllers Are Hacked: A Dataset of Simulated Cyberattacks on Water Networks](https://doi.org/10.5281/zenodo.25626764) (CC BY 4.0). It holds the per-scenario labels, features and model predictions for C-Town and Net6, and summary tables for all three networks.

This repository holds summary tables only. `results/richmond_labels` and the other Richmond folders without the pressure rule keep the results with the original labels; `docs/data_format.md` lists them. Labels, features and predictions for C-Town and Net6 are in the Zenodo dataset and can also be regenerated with the steps above. The Richmond network file, and the per-scenario files derived from it, are not included because the redistribution terms of the network file are not known to us.

## Safety

The scenarios describe the effect of a change (a pump held off, a start level shifted). The repository contains no access method, exploit or device-specific attack step. The networks are public benchmark models. Controllers and areas of Net6 and Richmond are assumptions of the study.

## Citation

See `CITATION.cff`.

## Licence

Code: Apache-2.0 (`LICENSE`). The C-Town files come from DHALSIM under the MIT licence (`THIRD_PARTY_NOTICES.md`).
