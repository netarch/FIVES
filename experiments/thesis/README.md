# Thesis experiment scripts

Copies of the scripts that produced the thesis numbers; each writes its outputs next to itself.

* `prec_recall/`: absolute precision/recall sweep, FIVES vs Operator (legacy and path-aware), 10
  topologies x 3 failure scenarios x 200 trials. `PY=<python> bash launch.sh FIVES,Operator shards logs`,
  then `python summarize.py --shard_dirs shards --out pr_summary.json`.
* The Arista testbed (pruned k=8 fat tree, 26 VRFs, 40 links, 16 ECMP paths) is driven by `./testbed/run_all.sh`.
