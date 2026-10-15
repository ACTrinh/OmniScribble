# Comparison media

The project page discovers comparison samples at build time. Create one folder per input and use `input.png`, `input.jpg`, `input.webp`, or `input.svg` for the common source sketch. Add any number of result GIFs beside it:

```text
comparisons/
└── ferris-wheel/
    ├── input.png
    ├── CogVideoX.gif
    ├── DynamiCrafter.gif
    ├── FlipSketch.gif
    ├── Live-Sketch.gif
    ├── MoSketch.gif
    ├── GroupSketch.gif
    └── Ours.gif
```

Folder and file counts are not fixed. `node scripts/build-project-page.mjs` scans every sample directory and writes the deployed `manifest.json`; the GitHub Pages workflow runs this automatically.
