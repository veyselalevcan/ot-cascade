# Network files

| Network | File | Source | SHA-256 |
|---|---|---|---|
| C-Town | `ctown/ctown_map.inp` (included) | DHALSIM, `examples/ctown_topology`, MIT licence | `6A688289B796D78A75F4D2AAB9F9AE370826645763CF227A360B447AAF75D2BE` |
| Net6 | `net6/Net6.inp` (copied by `analysis/fetch_networks.py`) | WNTR 1.5.0, `wntr/library/networks` | checked against the installed package |
| Richmond | `richmond/Richmond_standard.inp` (not included) | Centre for Water Systems, University of Exeter, https://www.exeter.ac.uk/research/centres/cws/resources/benchmarks/ | `912834FAF7A9A3556D4B9EE2B888074B69584CF44A26D434EE16B30888084E85` |

Download the Richmond file from the source page and save it under the name above. `analysis/fetch_networks.py` compares its hash with the file used in the study.

The controller file of C-Town comes from DHALSIM. For Net6 and Richmond, the study assumes one controller per control tank, holding every pump whose rule reads that tank. These files are written automatically when missing.
