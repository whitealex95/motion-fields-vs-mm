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

## Rebuild the Motion Fields value function

```sh
python3 tools/build_mf.py demo/data demo/data   # numpy only, ~6 min: k-NN graph + fitted value iteration
```

Writes `demo/data/mf.bin` / `mf.json` (k=15, delta=0.1, gamma=0.99, 18 heading bins x 3 speed bins over the
29,620 walk/run/push states).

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
