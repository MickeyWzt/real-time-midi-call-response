import { defineConfig } from "vite";
import { cpSync, copyFileSync, mkdirSync, readFileSync, readdirSync } from "node:fs";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";

const path = (relative: string) => fileURLToPath(new URL(relative, import.meta.url));
const outDir = path("../../../docs/live-ui/");

// The checked-in Pages graph is the release artifact. Cache a verified copy
// before Vite cleans outDir. Do not replace the standalone V9 player's graph.
const digest = "77ce101bdf048ec2407ab78d3a43a9ccee00e3d5a2350c3b23393ab724477eb5";
const assets = outDir + "assets/";
const graph = readdirSync(assets).find(name => name.endsWith(".onnx") &&
  createHash("sha256").update(readFileSync(assets + name)).digest("hex") === digest);
if (!graph) throw new Error("Restore the released six-row ONNX graph in docs/live-ui/assets before building.");
const cache = path("node_modules/.cache/live-player/");
mkdirSync(cache, { recursive: true });
copyFileSync(assets + graph, cache + "amt-variants.onnx");

export default defineConfig({
  root: path("../../../live-ui/"),
  base: "./",
  publicDir: false,
  resolve: { alias: [
    { find: /^\.\/amt-variants\.onnx\?url$/, replacement: cache.replaceAll("\\", "/") + "amt-variants.onnx?url" },
  ] },
  worker: { format: "es" },
  build: { outDir, emptyOutDir: true, assetsInlineLimit: 0 },
  plugins: [{
    name: "live-player-assets",
    writeBundle() {
      const built = readdirSync(assets).find(name => name.endsWith(".onnx"));
      if (!built || createHash("sha256").update(readFileSync(assets + built)).digest("hex") !== digest) {
        throw new Error("The Live worker must use the released six-row graph.");
      }
      // Keep full weights, local chunks, training data and other instruments out of Pages.
      mkdirSync(outDir + "model", { recursive: true });
      for (const name of ["Piano-NOTICE.md", "Essen-corpus-notice.txt", "LICENSE-Upstream-AMT.txt",
                          "onnxruntime-LICENSE.txt", "onnxruntime-ThirdPartyNotices.txt"]) {
        copyFileSync(path("public/model/" + name), outDir + "model/" + name.replace(/\.md$/, ".txt"));
      }
      cpSync(path("public/piano/grand/"), outDir + "piano/grand", { recursive: true });
    },
  }],
});
