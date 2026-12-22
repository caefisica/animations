// Writes a light copy of every reel and poster to public/media/light, for pages
// that embed them. An encoded file is kept in .light under the hash of its
// source, so a build encodes only new or changed media.
import { $, Glob } from "bun";
import { copyFile, mkdir, readdir, rm } from "node:fs/promises";

const MEDIA = "public/media";
const LIGHT = `${MEDIA}/light`;
const CACHE = ".light";

// Change VERSION with the settings below, or the cache keeps the old encodes.
const VERSION = 1;
const VIDEO = "-vf scale=720:-2 -c:v libx264 -crf 26 -preset slow -pix_fmt yuv420p -movflags +faststart -an".split(" ");
const POSTER = "-vf scale=720:-2 -c:v libwebp -quality 80".split(" ");

await mkdir(CACHE, { recursive: true });
await rm(LIGHT, { recursive: true, force: true });
await mkdir(LIGHT);

const used = new Set<string>();
for (const file of [...new Glob("*.{mp4,png}").scanSync(MEDIA)].sort()) {
  const source = `${MEDIA}/${file}`;
  const [slug, type] = file.split(".");
  const [ending, settings] = type === "mp4" ? ["mp4", VIDEO] : ["webp", POSTER];
  const hash = Bun.hash(await Bun.file(source).bytes(), VERSION).toString(16);
  const cached = `${hash}.${ending}`;
  used.add(cached);
  if (!(await Bun.file(`${CACHE}/${cached}`).exists())) {
    console.log(`Encoding ${file}`);
    const partial = `${CACHE}/partial.${ending}`;
    await $`ffmpeg -v error -y -i ${source} ${settings} ${partial}`;
    await $`mv ${partial} ${CACHE}/${cached}`;
  }
  await copyFile(`${CACHE}/${cached}`, `${LIGHT}/${slug}.${ending}`);
}

for (const file of await readdir(CACHE)) {
  if (!used.has(file)) await rm(`${CACHE}/${file}`);
}
