# BLADE talk

`blade-talk.pptx`: 30 slides for about 30 minutes, following the video
tutorials (`docs/videos`, branch `tutorial-videos`). Speaker notes hold the
narration and a target time per slide.

| Part | Slides | Tutorial episodes |
|------|--------|-------------------|
| Opening and roadmap | 1-2 | |
| Why benchmark algorithm design? | 3-12 | 1, 3 |
| Your first experiment | 13-18 | 1, 2 |
| Make it your own | 19-23 | 4, 5, 7 |
| What we learn | 24-28 | 6, leaderboard |
| Takeaways and questions | 29-30 | |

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

Numbers on slides 27 and 28 come from `docs/leaderboard.rst`. The code
evolution graph on slide 25 is illustrative data.
