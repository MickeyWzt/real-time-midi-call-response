import { defineConfig } from "vite";
import { cpSync, copyFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";

const path = (relative: string) => fileURLToPath(new URL(relative, import.meta.url));
const outDir = path("../../../docs/live-ui/");

export default defineConfig({
  root: path("../../../live-ui/"),
  base: "./",
  publicDir: false,
  worker: { format: "es" },
  build: { outDir, emptyOutDir: true, assetsInlineLimit: 0 },
  plugins: [{
    name: "live-player-assets",
    writeBundle() {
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
