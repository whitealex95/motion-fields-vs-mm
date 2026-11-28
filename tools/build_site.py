"""Export the shareable part of the notes folder to a GitHub Pages site.

Copies greedy.html, the demo (G1 data + precomputed Motion Fields table), KaTeX and the MF
build tools, and writes a public index.html in which the locally downloaded paper PDFs and
videos are replaced by links to the authors' / publishers' pages (copyright + GitHub's
100 MB file limit). Fails if any local href/src in the exported HTML points to a missing file.

Usage: python3 -I tools/build_site.py <src-notes-dir> <dest-site-dir>
"""
import os, re, shutil, sys

SRC, DST = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
REPO_URL = 'https://github.com/whitealex95/motion-fields-vs-mm'

PDF = {
    'papers/MotionFields_Lee2010.pdf': 'https://grail.cs.washington.edu/projects/motion-fields/motion-fields.pdf',
    'papers/LearnedMotionMatching_Holden2020.pdf': 'https://theorangeduck.com/media/uploads/other_stuff/Learned_Motion_Matching.pdf',
    'papers/related/Levine2012_ContinuousCharacterControl.pdf': 'https://graphics.stanford.edu/projects/ccclde/ccclde.pdf',
    'papers/related/Ling2020_MotionVAE.pdf': 'https://arxiv.org/pdf/2103.14274',
    'papers/related/Shi2024_A-MDM.pdf': 'https://arxiv.org/pdf/2306.00416',
    'papers/related/Chen2024_CAMDM.pdf': 'https://arxiv.org/pdf/2404.15121',
    'papers/related/Gou2025_ControlOperators.pdf': 'https://theorangeduck.com/media/uploads/other_stuff/ControlOperators.pdf',
    'papers/related/Wang2026_MotionBricks.pdf': 'https://arxiv.org/pdf/2604.24833',
    'papers/related/He2022_NeMF.pdf': 'https://arxiv.org/pdf/2206.03287',
    'papers/related/Muralikrishnan2025_SMF.pdf': 'https://arxiv.org/pdf/2504.04831',
    'papers/related/Yu2025_NRMF.pdf': 'https://arxiv.org/pdf/2509.09667',
    'papers/related/Chen2022_NeuralMotionFields_grasp.pdf': 'https://arxiv.org/pdf/2206.14854',
}

README = f"""# Motion Fields vs Motion Matching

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
"""

def sub_once(s, old, new, count=1):
    n = s.count(old)
    if n != count: raise SystemExit(f'expected {count} match(es) for: {old[:90]!r}, found {n}')
    return s.replace(old, new)

def public_index(s):
    s = sub_once(s, '</style>', '.vlink { padding: 14px 16px; background: var(--surface-2); font-size: 14px; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }\n'
                 '.yt { width: 100%; aspect-ratio: 16/9; border: 0; display: block; background: #000; }\n</style>')
    s = sub_once(s, ' 데모는 로컬 서버가 필요합니다: <code>sh demo/serve.sh</code> 실행 후 <code>http://localhost:8765/demo/</code>.',
                 f' 소스: <a href="{REPO_URL}" target="_blank">GitHub 저장소</a>.')
    s = sub_once(s, '<p class="lede">모든 파일은 이 폴더 안에 있습니다(<code>papers/</code>, <code>videos/</code>). PDF는 펼칠 때만 로드됩니다.</p>',
                 '<p class="lede">논문 PDF와 비디오는 저작권 때문에 이 사이트에 올리지 않고 저자·학회 페이지로 연결합니다.</p>')
    s = sub_once(s, '<div class="vlabel">공식 비디오 (4:39 · 720×480, 원본 .mov를 mp4로 컨테이너 변환)</div>\n'
                    '      <video class="sd" controls preload="metadata" poster="videos/MotionFields_Lee2010.jpg" src="videos/MotionFields_Lee2010.mp4"></video>',
                 '<div class="vlabel">공식 비디오 (4:39 · 720×480 QuickTime, YouTube 사본 없음)</div>\n'
                 '      <div class="vlink"><a href="https://grail.cs.washington.edu/projects/motion-fields/movs/motionfields_final.mov" target="_blank">▶ motionfields_final.mov (프로젝트 페이지 원본, 91 MB)</a></div>')
    s = sub_once(s, '<div class="vlabel">공식 비디오 (4:15 · 1080p)</div>\n'
                    '      <video controls preload="metadata" poster="videos/LearnedMotionMatching_Holden2020.jpg" src="videos/LearnedMotionMatching_Holden2020.mp4"></video>',
                 '<div class="vlabel">공식 비디오 (4:15 · YouTube)</div>\n'
                 '      <iframe class="yt" loading="lazy" src="https://www.youtube-nocookie.com/embed/16CHDQK4W5k" title="Learned Motion Matching" allow="accelerometer; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>')
    s = sub_once(s, '<div class="vlabel">보충 비디오 Extras (2:55 · 1080p · 손실함수/ablation)</div>\n'
                    '      <video controls preload="metadata" poster="videos/LearnedMotionMatching_Extras.jpg" src="videos/LearnedMotionMatching_Extras.mp4"></video>',
                 '<div class="vlabel">보충 비디오 Extras (2:55 · 1080p · 손실함수/ablation)</div>\n'
                 '      <div class="vlink"><a href="https://theorangeduck.com/media/uploads/other_stuff/LearnedMotionMatchingExtras.mp4" target="_blank">▶ LearnedMotionMatchingExtras.mp4 (저자 페이지 원본, 326 MB)</a></div>')
    s, n = re.subn(r'\n\s*<details class="pdf">.*?</details>', '', s)
    if n != 2: raise SystemExit(f'expected 2 PDF viewers, found {n}')
    # files section: drop the local papers/videos list
    s, n = re.subn(r'<ul class="files">\s*<li><code>papers/</code>.*?</ul>',
                   '<ul class="files">\n    <li>논문 PDF와 비디오는 원 저자·학회 페이지 링크로 대체했습니다(저작권, GitHub 파일 크기 제한).</li>\n  </ul>', s, flags=re.S)
    if n != 1: raise SystemExit('files list not found')
    s = sub_once(s, '(<code>demo/serve.sh</code>로 실행)', f'(로컬 클론에서는 <code>sh demo/serve.sh</code>) · <a href="{REPO_URL}" target="_blank">소스 저장소</a>')
    s = s.replace('>PDF (로컬)</a>', '>PDF</a>')
    for local, url in PDF.items():
        s = s.replace(f'href="{local}"', f'href="{url}"')
    return s

def copy(rel, dst_rel=None):
    a, b = os.path.join(SRC, rel), os.path.join(DST, dst_rel or rel)
    os.makedirs(os.path.dirname(b), exist_ok=True)
    if os.path.isdir(a): shutil.copytree(a, b, ignore=shutil.ignore_patterns('*.prev', '*.log', '.DS_Store'))
    else: shutil.copy2(a, b)

def main():
    if os.path.exists(DST):
        for name in os.listdir(DST):                     # keep .git, replace everything else
            if name == '.git': continue
            p = os.path.join(DST, name)
            (shutil.rmtree if os.path.isdir(p) else os.remove)(p)
    os.makedirs(DST, exist_ok=True)
    for rel in ['greedy.html', 'assets/notes.css', 'vendor/katex/katex.min.css', 'vendor/katex/katex.min.js',
                'vendor/katex/contrib/auto-render.min.js', 'vendor/katex/README.md', 'vendor/katex/LICENSE',
                'demo/index.html', 'demo/serve.sh', 'demo/js', 'demo/data', 'demo/vendor/three/three.module.js',
                'tools/build_mf.py', 'tools/mf_common.py', 'tools/build_site.py', 'tools/eval.mjs', 'tools/ladder.mjs']:
        copy(rel)
    os.makedirs(os.path.join(DST, 'vendor/katex/fonts'), exist_ok=True)
    for f in os.listdir(os.path.join(SRC, 'vendor/katex/fonts')):
        if f.endswith('.woff2'): copy(f'vendor/katex/fonts/{f}')
    open(os.path.join(DST, 'index.html'), 'w').write(public_index(open(os.path.join(SRC, 'index.html')).read()))
    open(os.path.join(DST, '.nojekyll'), 'w').write('')
    open(os.path.join(DST, 'README.md'), 'w').write(README)
    # every local href/src must exist
    bad = []
    for page in ['index.html', 'greedy.html', 'demo/index.html']:
        html = open(os.path.join(DST, page)).read(); base = os.path.dirname(os.path.join(DST, page))
        for ref in re.findall(r'(?:href|src|poster)="([^"#:?]+)"', html):
            if not os.path.exists(os.path.normpath(os.path.join(base, ref))): bad.append(f'{page}: {ref}')
        if 'papers/' in html or 'videos/' in html: bad.append(f'{page}: still mentions papers/ or videos/')
    if bad: raise SystemExit('broken references:\n  ' + '\n  '.join(bad))
    print('site exported to', DST)

main()
