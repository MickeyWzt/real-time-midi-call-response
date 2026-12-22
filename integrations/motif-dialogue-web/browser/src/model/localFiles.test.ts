// @vitest-environment node
import { expect, it } from "vitest";
import { findWeights } from "./localFiles";
import manifest from "./manifest.json";

function folder(entries: Record<string, number>) {
  const opened: string[] = [];
  function directory(path: string): FileSystemDirectoryHandle {
    return {
      async getDirectoryHandle(name: string) {
        const next = path + name + "/";
        if (Object.keys(entries).some(key => key.startsWith(next))) return directory(next);
        throw new DOMException("missing", "NotFoundError");
      },
      async getFileHandle(name: string) {
        const key = path + name;
        if (!(key in entries)) throw new DOMException("missing", "NotFoundError");
        opened.push(key);
        return {getFile: async () => ({size: entries[key]})};
      },
    } as unknown as FileSystemDirectoryHandle;
  }
  return {root:directory(""), opened};
}

it("selects the pinned blob inside a project without inspecting unrelated files", async () => {
  const blob = "hf_cache/hub/models--" + manifest.modelId.replace("/", "--") + "/blobs/" + manifest.sha256;
  const {root, opened} = folder({"other/file.bin":manifest.size, [blob]:manifest.size});
  const result = await findWeights(root);
  expect(result.file.size).toBe(manifest.size);
  expect(opened).toEqual([blob]);
});

it("recognizes the original model archive under a granted project folder", async () => {
  const {root, opened} = folder({"original/pytorch_model.bin": manifest.size});
  expect((await findWeights(root)).file.size).toBe(manifest.size);
  expect(opened).toEqual(["original/pytorch_model.bin"]);
});

it("accepts a granted snapshot, skips short downloads and ignores an unrelated snapshot", async () => {
  const filename = "pytorch_model.bin";
  const {root} = folder({[filename]:manifest.size});
  expect((await findWeights(root)).file.size).toBe(manifest.size);
  const missing = folder({[filename]:10, ["snapshots/other/" + filename]:manifest.size});
  await expect(findWeights(missing.root)).rejects.toThrow("没有找到匹配的底模");
  expect(missing.opened).toEqual([filename]);
});
