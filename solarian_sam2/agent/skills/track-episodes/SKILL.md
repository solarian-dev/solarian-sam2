---
name: track-episodes
description: Track an object through recorded Solarian episodes with SAM 2 (the solarian-sam2 `track` dataset op) to write per-frame bounding boxes and masks as training targets, episode by episode or in one batch, locally or on a GPU host. Use when the user wants targets for a target-conditioned UMI policy, or boxes/masks over recordings.
---

# Track recorded episodes with SAM 2

The `track` op writes `episodes/<n>/targets/<camera>.npz` into a new version of
a session: a `bbox` per row (x0, y0, x1, y1 in video pixels, -1 where the object
is lost) and, unless `mask=false`, a bit-packed `mask`. `solarian-umi` trains
target-conditioned policies on it. Full reference: the solarian-sam2 README.

## 1. Work in a computed dataset

Track in a computed dataset so the recorded session stays untouched:

```bash
solarian dataset new data/<session> data/<session>-curated
```

## 2. Pick the prompt

Each episode needs a prompt: a point on the object, or a box around it, on one
frame. `frame: -1` is the last frame. For a pick, the last frame is usually the
clearest, with the object in the gripper. `prompt` applies to every episode;
`prompts` sets single episodes by index and wins over it.

Pixel coordinates come from the user, who sees the frames (Solarian Base, or
the video). Do not guess them.

## 3. Track

Episode by episode, with the model loaded once:

```bash
solarian dataset apply data/<session>-curated track --online --param camera=camera0.rgb
solarian dataset redo data/<session>-curated@01-track 0 --param 'prompt={frame: -1, point: [730, 711]}'
solarian dataset accept data/<session>-curated@01-track 0
# ... each episode, then:
solarian dataset close data/<session>-curated@01-track
```

Or every episode in one batch from a shared prompt, then redo only the bad ones:

```bash
solarian dataset apply data/<session>-curated@source track --review --param 'prompt={frame: -1, point: [820, 576]}'
solarian dataset redo data/<session>-curated@02-track 1 --param 'prompt={frame: 12, point: [810, 590]}'
```

Options: `--param model=tiny|small|base_plus|large` (default tiny),
`res` (default 1024), `crop=auto|none|[x0, y0, x1, y1]` (auto trims a
fisheye's black border).

## 4. On a GPU host

Without a local GPU, serve it elsewhere and point the op at it:

```bash
solarian run-service sam2-tracker --model tiny --res 1024          # on the GPU host
SAM2_TRACKER_URL=http://<gpu-host>:8765 solarian dataset session data/<session>-curated@01-track
```

The server must run the op's `model` and `res`; the op refuses one that does not.

## 5. Check the result

A prompt that misses tends to segment the table or the whole view, which still
counts as found on every frame. Look at `box_area` in the episode's targets
coverage (the median share of the frame the box covers): a large value means a
bad prompt. Redo those episodes with a better point.
