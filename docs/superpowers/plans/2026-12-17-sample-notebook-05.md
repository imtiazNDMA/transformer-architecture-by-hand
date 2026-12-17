# Sample Notebook 05 Implementation Plan

**Goal:** one finished notebook, 05_scaled_dot_product_attention, that sets the style and depth for the course.
**Spec:** `../specs/2026-12-17-transformer-course-design.md`. The other notebooks get their own plan after the owner reviews this one.
**Execution:** inline, in this session.

## Decisions
- Weight layout is the paper's: `Q = X @ W_Q`, with `W_Q` of shape (d_model, d_k). The first course used (outputs, inputs); the notebook says so.
- Hand example: tokens `17`, `Dec`, `2026`; features [day, month, year, number]; d_k = 4, d_v = 2.
  Scaled scores are permutations of 0, 1, 2, so every softmax row is {0.6652, 0.2447, 0.0900}.
- d_v = 2 so values and outputs can be drawn on a plane (outputs stay inside the triangle of values).
- The progress diagram is a generated PNG, shown from markdown.
- `transformer.py` waits until notebook 13, the first to use it.

## Tasks
- [x] 1. Repo: uv project, copied scripts, licence, README. Check: `uv sync` succeeds.
- [x] 2. `scripts/make_figures.py`: `draw(done, now, path)` writes `docs/images/progress_05.png`. Check: look at it against the supplied diagram.
- [x] 3. Notebook 05. Check: runs from a clean kernel; hand values asserted; every figure looked at.
- [x] 4. `student/` generated. Check: runs without errors with blank exercises, and contains no solutions.

## Review focus
- Blank student exercises must print "not done yet", not crash.
- Softmax must not overflow on large scores.
- The attention function must accept both (T, d) and (batch, T, d).
- Sliders at their extremes must not produce errors or NaN.
- Shuffling the tokens must shuffle the outputs the same way.
