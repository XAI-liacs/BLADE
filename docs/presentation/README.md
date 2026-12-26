# BLADE talk

`blade-talk.pptx`: 36 slides for about 40 minutes, then 3 slides of references.
The hands-on parts follow the video tutorials (`docs/videos`, branch
`tutorial-videos`); part 4 adds our research on analysing and extending these
methods. Speaker notes hold the narration and a target time per slide. For a
30-minute slot, hide slides 7, 27-29, 33 and 34.

| Part | Slides | Tutorial episodes |
|------|--------|-------------------|
| Opening and roadmap | 1-2 | |
| Why benchmark algorithm design? | 3-13 | 1, 3 |
| Your first experiment | 14-19 | 1, 2 |
| Make it your own | 20-24 | 4, 5, 7 |
| What we learn | 25-34 | 6, leaderboard, papers |
| Takeaways and questions | 35-36 | |
| References | 37-39 | |

The style combines the Universiteit Leiden template (logo, arc layouts,
Merriweather and Arial, navy) with the BLADE visuals (dark glow, violet, pink,
amber and mint accents, the leaf). `blade-leiden-template.pptx` is the empty
template for other BLADE talks; its colours are theme colours.

## Rebuilding

Edit the deck in PowerPoint, or change `build_deck.py` and run it. It
overwrites `blade-talk.pptx`, including edits made in PowerPoint.

```bash
uv run --with python-pptx python docs/presentation/build_deck.py
```

`make_template.py` (needs the original Leiden template) and `make_assets.py`
(needs `docs/videos`) are only needed to change the template or the images.
`make_figures.py` redraws the research figures: the code evolution graph on
slide 26, from one leaderboard run on Zenodo, and the figures on slides 27-29,
cropped from our arXiv papers:

```bash
uv run --with remotezip python docs/presentation/make_figures.py
```

Numbers on slides 31 and 32 come from `docs/leaderboard.rst`.
