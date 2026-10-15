import { cp, mkdir, readdir, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const source = path.join(root, "project-site");
const output = path.join(root, "site-dist");
const inputExtensions = new Set([".png", ".jpg", ".jpeg", ".webp", ".svg"]);
const resultExtensions = new Set([".gif", ".webp", ".mp4", ".webm"]);
const resultPattern = /^(.+)_(livesketch|flipsketch|groupsketch|mosketch|ours|cogvideo|cogvideox|dynami|dynamicrafter)$/i;

const methodNames = {
  livesketch: "Live-Sketch",
  flipsketch: "FlipSketch",
  groupsketch: "GroupSketch",
  mosketch: "MoSketch",
  ours: "Ours",
  cogvideo: "CogVideoX",
  cogvideox: "CogVideoX",
  dynami: "DynamiCrafter",
  dynamicrafter: "DynamiCrafter",
};

const groupConfigs = [
  {
    key: "sketch",
    directory: "comparisons",
    order: ["bird", "skydive"],
    methods: ["Live-Sketch", "FlipSketch", "GroupSketch", "MoSketch", "Ours"],
  },
  {
    key: "video",
    directory: "comparisons_video",
    order: ["balloon"],
    methods: ["DynamiCrafter", "CogVideoX", "Ours"],
  },
  {
    key: "occlusion",
    directory: "occlusion",
    order: ["traffic", "train"],
    methods: ["MoSketch", "Ours"],
  },
];

const captions = {
  park: "A man swinging rhythmically on a swing set. In the foreground, a playful dog runs in energetic circles on the grass in front of him.",
  bird: "Flocks of swallows fly south to escape the cold.",
  skydive: "A skydiver with a plane flying past in the background, amidst drifting clouds.",
  traffic: "A woman walks across the zebra crossing. Behind her, a man walks a small dog on a leash. After they finish crossing, a car on the left starts moving forward.",
  train: "A subway train passing by on the tracks.",
  balloon: "The hot air balloon gently rises as clouds float lazily by.",
};

const displayName = (value) => value
  .replace(/[_-]+/g, " ")
  .replace(/\b\w/g, (letter) => letter.toUpperCase());

async function scanGroup(config) {
  const directory = path.join(source, config.directory);
  const entries = (await readdir(directory, { withFileTypes: true })).filter((entry) => entry.isFile());
  const samples = new Map();

  const ensureSample = (id) => {
    if (!samples.has(id)) samples.set(id, { id, title: displayName(id), caption: captions[id] || "Coming soon", input: null, results: [] });
    return samples.get(id);
  };

  for (const entry of entries) {
    const extension = path.extname(entry.name).toLowerCase();
    const basename = path.basename(entry.name, extension);
    const match = basename.match(resultPattern);

    if (match && resultExtensions.has(extension)) {
      const sample = ensureSample(match[1]);
      const method = methodNames[match[2].toLowerCase()] || displayName(match[2]);
      sample.results.push({ method, src: `${config.directory}/${entry.name}` });
    } else if (inputExtensions.has(extension)) {
      const sample = ensureSample(basename);
      sample.input = `${config.directory}/${entry.name}`;
    }
  }

  const sampleOrder = new Map(config.order.map((id, index) => [id, index]));
  const methodOrder = new Map(config.methods.map((method, index) => [method, index]));
  return [...samples.values()]
    .filter((sample) => sample.input || sample.results.length)
    .map((sample) => ({
      ...sample,
      results: sample.results.sort((a, b) => (methodOrder.get(a.method) ?? 99) - (methodOrder.get(b.method) ?? 99)),
    }))
    .sort((a, b) => (sampleOrder.get(a.id) ?? 99) - (sampleOrder.get(b.id) ?? 99) || a.id.localeCompare(b.id));
}

async function buildManifest() {
  const groups = {};
  for (const config of groupConfigs) groups[config.key] = await scanGroup(config);
  return { generatedAt: new Date().toISOString(), groups };
}

await rm(output, { recursive: true, force: true });
await mkdir(output, { recursive: true });
await cp(source, output, { recursive: true, filter: (item) => path.basename(item) !== "README.md" });
await cp(path.join(root, "figure"), path.join(output, "figure"), { recursive: true });
const manifest = await buildManifest();
await writeFile(path.join(output, "comparisons", "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
await writeFile(path.join(output, ".nojekyll"), "", "utf8");
const counts = Object.entries(manifest.groups).map(([group, samples]) => `${group}: ${samples.length}`).join(", ");
console.log(`Built project page (${counts}) at ${output}`);
