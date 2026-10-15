# Comparison media

The build script discovers samples from filename prefixes. No sample count is fixed.

```text
project-site/
├── comparisons/                 # sketch-based models
│   ├── park.svg                 # common input
│   ├── park_livesketch.gif
│   ├── park_flipsketch.gif
│   ├── park_groupsketch.gif
│   ├── park_mosketch.gif
│   └── park_ours.gif
├── comparisons_video/           # video generation models
│   ├── balloon.svg
│   ├── balloon_dynami.mp4
│   ├── balloon_cogvideo.mp4
│   └── balloon_ours.gif
└── occlusion/                   # occluded-object examples
    ├── traffic.svg
    ├── traffic_mosketch.gif
    └── traffic_ours.gif
```

Run `node scripts/build-project-page.mjs` after adding media. The script writes `site-dist/comparisons/manifest.json`, and the page displays every discovered result for each sample.
