import { build } from 'esbuild';
import { copyFile, cp, mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';

process.chdir(fileURLToPath(new URL('../', import.meta.url)));
const released = '../docs/live-ui';
const assets = await readdir(released + '/assets');
const workers = assets.filter(name => /^inference\.worker-[\w-]+\.js$/.test(name));
if (workers.length !== 1) throw new Error('Expected one released inference worker in docs/live-ui/assets');
await mkdir('public/assets', {recursive: true});
for (const name of assets) {
  if (/^(amt-variants-|inference\.worker-|ort-wasm-)/.test(name)) {
    await copyFile(released + '/assets/' + name, 'public/assets/' + name);
  }
}
for (const dir of ['model', 'piano/grand']) {
  await cp(released + '/' + dir, 'public/' + dir, {recursive: true});
}
await copyFile('../LICENSE', 'public/model/Source-LICENSE.txt');

await build({
  entryPoints:['instrument/live-ui/home-setup.js'], bundle:true, format:'esm', target:'es2022',
  tsconfig:'tsconfig.json', minify:true, outfile:'public/assets/home-setup.js',
});
const {outputFiles:[file]} = await build({
  entryPoints:['instrument/live-ui/live.js'], bundle:true, format:'esm', target:'es2022',
  tsconfig:'tsconfig.json', minify:true, write:false, legalComments:'eof',
  plugins:[{
    name:'released-piano-worker',
    setup(builder) {
      builder.onLoad({filter:/[\\/]model[\\/]BrowserModel\.ts$/}, async ({path}) => {
        const source = await readFile(path, 'utf8');
        if (!source.includes('./inference.worker.ts')) throw new Error('Check browser worker integration');
        return {loader:'ts', contents:source.replace('./inference.worker.ts', './' + workers[0])};
      });
    }
  }]
});
const path = '/assets/live.js';
await writeFile('public' + path, file.contents);
const script = path + '?v=' + createHash('sha256').update(file.contents).digest('hex').slice(0,12);
const html = (await readFile('instrument/live-ui/index.html','utf8')).replace('./live.js', script);
await writeFile('instrument/studio.html', html);
