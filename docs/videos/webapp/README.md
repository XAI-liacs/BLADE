# Web app recordings

Scripted screen recordings (1920×1080, 60 fps, no sound) of the BLADE web
app: a cursor moves, clicks, types and scrolls. Waiting time is left out.

| Video | Shows | Used in |
|-------|-------|---------|
| `runs` | experiment list, run table, configuration, experiment log | episode 6, scene 2 |
| `convergence` | convergence plot, "Aggregate runs", box plot | episode 6, scene 3; episode 1, scene 8 |
| `evolution` | the code evolution graph of one run | episode 6, scene 4 |
| `solutions` | top solutions, conversation log | episode 6, scene 5 |

## Recording

Start the web app in the folder that holds your `results/`, then record:

```bash
cd my-experiment && uv run iohblade-webapp                  # terminal 1
NODE_PATH=$(npm root -g) node docs/videos/webapp/record.js  # terminal 2 -> out/
```

Add scene names to record only some. Options: `--experiment NAME` (default:
the first one), `--url` (default `http://localhost:8501`), `--speed 0.8`,
`--fps 10` for a quick preview, `--out DIR`.
Use a finished experiment with at least two
methods, two problems and three seeds. Needs Playwright (with Chromium) and
`ffmpeg`; tested with Streamlit 1.66.

## Demo results

`demo/` makes results without an LLM: a scripted stand-in writes variants
of differential evolution, which BLADE evaluates as usual.

```bash
uv run iohblade run docs/videos/webapp/demo/experiment.yml  # about 15 min on 4 cores
```

`demo/circle_packing.yml` is the experiment of episode 1, with a stand-in that
writes circle packing heuristics. The episode shows its quick run:

```bash
uv run iohblade run docs/videos/webapp/demo/circle_packing.yml \
  --set experiment.runs=1 --set experiment.budget=10 \
  --set experiment.output_dir=results-episode-1/quick  # about 1.5 min
```

**These results say nothing about LLMs or about LLaMEA versus random
search.** The LLM column shows `scripted-demo`; for the published videos,
record a real experiment, or say on screen that the data is a demo.
