# Attribution graphs: interactive viewer

Eight attribution graphs of Qwen3-8B writing an offspring algorithm in
LLaMEA (Sec. 5 and Appendix of the paper), traced with circuit-tracer and
the `mwhanna/qwen3-8b-transcoders`, in the attribution-graph viewer that
ships with circuit-tracer (Anthropic, MIT licence, see `LICENSE` and
`FRONTEND_README.md`).

| Example | Parent | Feedback in the prompt |
|---|---|---|
| 1 | crashed | `TypeError: gradient() got an unexpected keyword argument 'epsilon'` |
| 2 | crashed | `TypeError: argmin() got an unexpected keyword argument 'key'` |
| 3 | crashed | `TypeError: gradient() got an unexpected keyword argument 'epsilon'` |
| 4 | working | its score only |

Each example has two graphs: the target is the first token where the
offspring departs from its parent (`edit`; for crashed parents the first
token of the fix of the line named in the error), or a token of the same
response that copies the parent (`copy`). Examples 1-3 are crashed
parents whose fix is on the line named in the error, chosen for a large
effect: they rank 1st, 2nd and 4th by the increase of the error
message's share from copy to edit among the 22 crashed parents in the
paper (Table "attribution graphs"), so they illustrate the effect rather
than its typical size. Example 4 is the working parent with the shortest
prompt.

## Open

```bash
cd experiments/mi/exp02_feedback_attribution/graph_viewer
python -m http.server 8000
```

Then open <http://127.0.0.1:8000/> (use `127.0.0.1`, not `localhost`:
on `localhost` the viewer loads its data from Anthropic's server instead).
The page loads d3 and a few libraries from transformer-circuits.pub and
unpkg.com, so it needs an internet connection. Choose a graph at the top
left; the pruning slider hides weaker nodes.

## What to read in it

The graphs are pruned to the nodes that carry 50% and the edges that
carry 80% of the influence on the target. Nodes are transcoder features
and error nodes per layer and token position, with the token embeddings
at the bottom. The replacement score is only 0.10-0.15: most of
the influence runs through error nodes, which have no interpretation, so
the graphs show *where* in the prompt the influence comes from, not a
circuit of interpretable features. Feature detail panels stay empty: the
viewer has no activation examples for these transcoders.

Files: `data/graph-metadata.json` (list of graphs), `graph_data/*.json`
(pruned graphs). Built by `../scripts/06_attribution_graphs.py --records
... --save-dir ...` (`NODE_THRESHOLD=0.5 EDGE_THRESHOLD=0.8`); the
per-token influence of each graph is in `../results/cf/graphs/`.
