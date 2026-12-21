# Process

How a reel goes from idea to published. The visual rules come from a side by
side look at three published physics reels (liquid argon, Lorenz attractor,
Hulse-Taylor pulsar) against our three scenes, on 2026-12-20.

## Steps

1. **Brief.** Put it in the pull request before any code: the one question the
   viewer asks, the answer in one sentence, the beats with seconds, and where
   each number comes from.
2. **Preview.** Render at 540×960, 15 fps (see the README). The reels
   without Manim have no preview size: look at single frames.
3. **Review.** `mise run review VIDEO` writes `VIDEO.sheet.png` and prints
   length, audio, and stretches where nothing moves. Open the sheet and check
   it against the list below. Fix, render, review again. After three rounds,
   report what still fails.
4. **Final.** Render at 1080×1920, run the review on the final file, and state
   in the pull request that the sheet was read. A scene is not done on tests
   and the file size.

## What the reference does that ours did not

| | Reference | Ours at review time |
| --- | --- | --- |
| Scene size | Full page width, about 45% of the height | About 40% of the width, 25% of the height |
| What moves | One atom followed with a trail, a live clock (`t = 43,2 ps`) | Sommerfeld fills once and stops; the heat capacity curve hugs the axis |
| Words | A question over each chart (`¿se mueven al azar?`) and a caption under the scene that changes with the beat | One formula and one note for the whole reel |
| Charts | Two, one answering the other: measured against random, then how far they drift | One chart that repeats the formula |
| Numbers | Computed from the simulation and named: software, model, ensemble | Textbook constants, typed in |
| Length | 6 to 8 s for one idea, 27 s when the beats change | 14 to 28 s |
| Audio | Yes | None |

## Checklist for the sheet

- The subject is visible in the first 0.5 s. The sheet's first tile must not be
  an empty page.
- The scene fills the page width. Nothing but the title sits above it.
- Something moves at every moment. The report lists any stretch of 0.5 s or
  more with no change, and none is allowed.
- Motion starts on frame 0. A scene starts complete and moving: no fade-in
  with a stopped clock, no title card, no `wait()`. Run every fade in the same
  `play` as the clock, and keep the sphere turning through the final hold.
- A value that starts at zero still moves: give a speed a floor, and
  interpolate between simulation frames instead of repeating one.
- Each beat has a caption in plain words. The formula appears when the beat
  earns it, not from the first frame.
- Every number on screen comes from code that computes it, with a test, and
  the source line names the method.
- Text is 30 Typst points or larger and does not touch an edge.
- The end keeps moving, never a freeze. A reel with beats ends on its answer. A
  reel of one idea may fade while the scene still turns.

## Decisions

- **Not copied:** the logo (the videos carry no branding) and the monospace
  font (the Typst serif is ours).
- **Audio:** the reels render silent. Pick a track in Instagram's library when
  publishing, so the licence stays with the platform.
- **Review tool:** `animations.review` uses ffmpeg only. It reads the sheet's
  frames at even times and compares frames at 10 fps. It cannot judge a layout,
  so reading the sheet stays the gate.
