import { cp, mkdir, readdir, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const source = path.join(root, "project-site");
const comparisons = path.join(source, "comparisons");
const output = path.join(root, "site-dist");
const imageExtensions = new Set([".png", ".jpg", ".jpeg", ".webp", ".svg"]);
const resultExtensions = new Set([".gif", ".webp"]);

const displayName = (value) => value
  .replace(/[_-]+/g, " ")
  .replace(/\b\w/g, (letter) => letter.toUpperCase())
  .replace(/Cogvideox/i, "CogVideoX")
  .replace(/Dynamicrafter/i, "DynamiCrafter")
  .replace(/Flipsketch/i, "FlipSketch")
  .replace(/Live Sketch/i, "Live-Sketch")
  .replace(/Mosketch/i, "MoSketch")
  .replace(/Groupsketch/i, "GroupSketch");

async function buildManifest() {
  const entries = await readdir(comparisons, { withFileTypes: true });
  const samples = [];

  for (const entry of entries.filter((item) => item.isDirectory()).sort((a, b) => a.name.localeCompare(b.name))) {
    const directory = path.join(comparisons, entry.name);
    const files = (await readdir(directory, { withFileTypes: true })).filter((item) => item.isFile());
    const input = files.find((file) => file.name.toLowerCase().startsWith("input.") && imageExtensions.has(path.extname(file.name).toLowerCase()));
    const results = files
      .filter((file) => resultExtensions.has(path.extname(file.name).toLowerCase()) && !file.name.toLowerCase().startsWith("input."))
      .sort((a, b) => a.name.localeCompare(b.name))
      .map((file) => ({ method: displayName(path.basename(file.name, path.extname(file.name))), src: `comparisons/${entry.name}/${file.name}` }));

    samples.push({ id: entry.name, title: displayName(entry.name), input: input ? `comparisons/${entry.name}/${input.name}` : null, results });
  }

  return { generatedAt: new Date().toISOString(), samples };
}

await rm(output, { recursive: true, force: true });
await mkdir(output, { recursive: true });
await cp(source, output, { recursive: true, filter: (item) => path.basename(item) !== "README.md" });
await cp(path.join(root, "figure"), path.join(output, "figure"), { recursive: true });
const manifest = await buildManifest();
await writeFile(path.join(output, "comparisons", "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
await writeFile(path.join(output, ".nojekyll"), "", "utf8");
console.log(`Built project page with ${manifest.samples.length} comparison sample(s) at ${output}`);
