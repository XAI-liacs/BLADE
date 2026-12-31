# Animated scenes

Renders the intro, the outro and every cutscene as an animated MP4
(1920×1080, 60 fps, H.264, no sound), directly from the SVG stills. It
replaces the Veo step: text stays sharp, nothing is invented, and the same
input always gives the same video.

```bash
uv run python docs/videos/cutscenes/make_cutscenes.py        # the stills
NODE_PATH=$(npm root -g) node docs/videos/animate/render.js  # all scenes -> out/
```

Needs Playwright (with Chromium), `ffmpeg` and the Inter font. The videos
in `out/` are not committed. Options:

| Option | Meaning |
|--------|---------|
| `aad ceg bench-03` | only the scenes whose name starts with one of these |
| `--speed 0.8` | slower (or faster), to fit the narration |
| `--fps 10` | quick preview |
| `--at 3.5` | one PNG at that second instead of a video |
| `--jobs 4` | browsers rendering in parallel |

The last frame of every video is the still itself, so freeze it in the
editor to hold a scene for longer. The outro starts on the intro's last
frame. `lower-third` is not rendered: animate it in the video editor.

## How it works

- `render.js` opens a still in Chromium, sets the scene to the exact time
  of each frame, captures it and pipes it to `ffmpeg`. It is not a live
  recording, so a slow machine does not drop frames.
- `scenes.js` has one timeline per scene, in seconds. Change timings here.
- `stage.js` has the building blocks: `show`, `pop`, `grow` (draw a line),
  `sweep` (curves from left to right), `type`, `pulse` (a light along a
  line) and `glow`.

Timelines find elements by position, text or drawing order. After changing
the layout of a still in `make_cutscenes.py`, check its scene again.
