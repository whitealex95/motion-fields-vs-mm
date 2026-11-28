# Motion Fields vs Motion Matching

Study notes comparing **Motion Fields** (Lee et al., SIGGRAPH Asia 2010) with **Motion Matching** /
**Learned Motion Matching** (Holden et al., SIGGRAPH 2020), plus an interactive Unitree G1 demo that runs
both controllers side by side on the same motion database. Text is in Korean.

- **Notes**: https://jhkim.me/motion-fields-vs-mm/ — equations, differences, related work
- **Derivation**: https://jhkim.me/motion-fields-vs-mm/greedy.html — 7 edits that turn the Motion Fields
  equations into Motion Matching (why MM is a "greedy approximation" of MF)
- **Demo**: https://jhkim.me/motion-fields-vs-mm/demo/ — MM (discrete jumps + inertialization) vs MF
  (per-frame k-NN re-weighting + value function), with DB timelines, per-decision cost/Q inspectors,
  time series and scripted scenarios

## Run locally

```sh
sh demo/serve.sh          # then open http://localhost:8765/demo/
```

Browsers cannot load ES modules or the data files from `file://`, hence the local server.

## Rebuild the Motion Fields value function / fair-comparison table

```sh
python3 tools/build_mf.py demo/data demo/data   # numpy only, ~15 min: k-NN graph + fitted value iteration
node tools/eval.mjs 20 1                        # 20 random starts x 4 scenarios -> demo/data/eval.json
node tools/ladder.mjs 20 1                      # MF -> MM ladder (greedy.html steps) -> demo/data/ladder.json
```

`build_mf.py` writes `mf.bin` (k-NN graph) and one value table per reward variant (`mfV_<name>.bin`;
k=15, delta=0.1, gamma=0.99, 18 heading bins x 3 speed bins over the 29,620 walk/run/push states).
Reward: `R = -(|heading err| + lambda_s |speed - v*| + lambda_m |movement-direction err|)`; default
lambda_s=0.6, lambda_m=0.5, plus sensitivity variants.

## MF -> MM ladder

The demo's right panel can switch through controllers that apply the greedy.html steps one by one
(`demo/js/ladder.js`): one-hot + snap, DB playback + inertialization, commit every 0.15 s, trajectory cost
inside the k-NN set, and finally global candidates, which reproduces MM frame-for-frame. Side branches use
MF's learned V inside MM's global search (with/without a pose-continuity penalty).

## Fair comparison

Both controllers get the same command stream and the same speed targets (walk 1.1 / run 2.5 m/s);
motionmatching-g1's original MM targets (2 / 5 m/s) are available as a toggle. Results are reported over
random start frames and command timings (mean +- std), against the common targets, with heading and
movement-direction errors. What is deliberately *not* matched is what is being compared: trajectory
matching vs reward + value function, decision frequency/scope, and playback vs velocity integration.

## Credits

- **G1 model, motion database, FK and the motion-matching controller logic** — from
  [motionmatching-g1](https://github.com/whitealex95/motionmatching-g1)
  (G1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `unitree_g1`;
  motion data: [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (Ubisoft La Forge),
  retargeted with [GMR](https://github.com/YanjieZe/GMR)).
- **Papers** — Lee, Wampler, Bernstein, Popović, Popović, *Motion Fields for Interactive Character Locomotion*
  (2010); Holden, Kanoun, Perepichka, Popa, *Learned Motion Matching* (2020). PDFs and videos are linked,
  not redistributed.
- [three.js](https://threejs.org/) and [KaTeX](https://katex.org/) (MIT).
