"""Build the browser AMT graph from the pinned Stanford checkpoint's storage layout.

Usage: python -m pip install onnx==1.17.0
       python scripts/build-browser-amt.py path/to/pytorch_model.bin

The ONNX file contains operations and tensor offsets. Its external data file is
the original checkpoint, including its ZIP headers, downloaded by the browser.
"""
import argparse
import hashlib
import io
import json
import math
import pickle
import struct
import zipfile
from collections import OrderedDict
from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
REVISION = "fa800530aa1126dd6b58b38f3bdb8fcec9c9d4f5"
MODEL_ID = "stanford-crfm/music-small-800k"
SIZE = 512433185
SHA256 = "45af5006d529a19af3654c729192c072f3aeb9e7e13e9eaf92c19bfd7c87e4d8"
CHUNK_SIZE = 8 * 1024 * 1024


def fingerprint(path):
    whole = hashlib.sha256()
    chunks = []
    with path.open("rb") as stream:
        while block := stream.read(CHUNK_SIZE):
            whole.update(block)
            chunks.append(hashlib.sha256(block).hexdigest())
    if path.stat().st_size != SIZE or whole.hexdigest() != SHA256:
        raise ValueError(f"Expected {MODEL_ID} at revision {REVISION}")
    return dict(modelId=MODEL_ID, revision=REVISION, size=SIZE, sha256=SHA256,
                chunkSize=CHUNK_SIZE, chunks=chunks)


def tensor_view(storage, offset, shape, strides, _requires_grad, _hooks):
    return storage, offset, shape, strides


class LayoutReader(pickle.Unpickler):
    """Read only the OrderedDict, storage references and tensor views in data.pkl."""
    def find_class(self, module, name):
        return {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): float,
            ("torch._utils", "_rebuild_tensor_v2"): tensor_view,
        }[(module, name)]

    def persistent_load(self, record):
        kind, dtype, storage_id, _, size = record
        if kind != "storage" or dtype is not float:
            raise ValueError("Expected a float32 storage")
        return storage_id, size


def checkpoint_tensors(path):
    tensors = []
    with zipfile.ZipFile(path) as archive, path.open("rb") as stream:
        layout = LayoutReader(io.BytesIO(archive.read("pytorch_model/data.pkl"))).load()
        for name, view in layout.items():
            if name == "token_out_embeddings" and view is None:
                continue  # The output head shares wte.weight.
            (storage_id, count), element_offset, shape, strides = view
            member = archive.getinfo("pytorch_model/data/" + storage_id)
            if member.compress_type != zipfile.ZIP_STORED or member.file_size != 4 * count:
                raise ValueError(f"Unexpected storage format for {name}")
            elements = 1
            for axis, stride in zip(reversed(shape), reversed(strides)):
                if stride != elements:
                    raise ValueError(f"Non-contiguous tensor {name}")
                elements *= axis
            if element_offset < 0 or element_offset + elements > count:
                raise ValueError(f"Out-of-bounds tensor {name}")
            # ZipInfo.extra is the central-directory field. The local header
            # has its own extra field, including PyTorch's alignment padding.
            stream.seek(member.header_offset)
            header = stream.read(30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError(f"Invalid local ZIP header for {name}")
            filename_length, extra_length = struct.unpack_from("<HH", header, 26)
            start = member.header_offset + 30 + filename_length + extra_length
            tensor = TensorProto(name=name, data_type=TensorProto.FLOAT, dims=shape,
                                 data_location=TensorProto.EXTERNAL)
            for key, value in (("location", "weights.bin"), ("offset", start + 4 * element_offset),
                               ("length", 4 * elements)):
                tensor.external_data.add(key=key, value=str(value))
            tensors.append(tensor)
    return tensors


def make_graph(weights, *, width=768, heads=12, layers=12, vocab=55028):
    """GPT-2 with an explicit causal mask and incremental keys and values."""
    head_dim = width // heads
    value_info = helper.make_tensor_value_info
    f32, i32, i64 = TensorProto.FLOAT, TensorProto.INT32, TensorProto.INT64
    inputs = [value_info("ids", i32, ["seq"]), value_info("positions", i32, ["seq"]),
              value_info("mask", f32, ["seq", "total"])]
    outputs = [value_info("logits", f32, [vocab])]
    initializers = list(weights)
    nodes = []

    def const(name, dtype, dims, values):
        initializers.append(helper.make_tensor(name, dtype, dims, values))
        return name

    def op(kind, name, *args, **attributes):
        nodes.append(helper.make_node(kind, list(args), [name], name=name, **attributes))
        return name

    def layer_norm(x, prefix):
        return op("LayerNormalization", prefix + "/normalized", x, prefix + ".weight",
                  prefix + ".bias", axis=-1, epsilon=1e-5)

    def linear(x, prefix):
        # GPT-2 Conv1D stores matrix weights in [in, out] order.
        return op("Gemm", prefix + "/output", x, prefix + ".weight", prefix + ".bias")

    def to_heads(x):
        shaped = op("Reshape", x + "/shaped", x, "head_shape")
        return op("Transpose", x + "/heads", shaped, perm=[1, 0, 2])

    const("head_shape", i64, [3], [-1, heads, head_dim])
    const("hidden_shape", i64, [2], [-1, width])
    const("last_index", i64, [1], [-1])
    const("axis_zero", i64, [1], [0])
    for name, scalar in (("gelu_cubic", 0.044715), ("sqrt_2_pi", math.sqrt(2 / math.pi)),
                         ("one", 1.0), ("half", 0.5)):
        const(name, f32, [], [scalar])

    tokens = op("Gather", "token_embeddings", "wte.weight", "ids", axis=0)
    positions = op("Gather", "position_embeddings", "wpe.weight", "positions", axis=0)
    x = op("Add", "embeddings", tokens, positions)
    for i in range(layers):
        block = f"h.{i}"
        attn = block + ".attn"
        qkv = linear(layer_norm(x, block + ".ln_1"), attn + ".c_attn")
        q, k, v = [attn + "/" + key for key in ("q", "k", "v")]
        nodes.append(helper.make_node("Split", [qkv], [q, k, v], name=attn + "/split", axis=1))
        for tag, tensor in (("k", k), ("v", v)):
            previous = f"past_{tag}_{i}"
            present = f"present_{tag}_{i}"
            inputs.append(value_info(previous, f32, [heads, "past", head_dim]))
            outputs.append(value_info(present, f32, [heads, "total", head_dim]))
            op("Concat", present, previous, to_heads(tensor), axis=1)
        keys_t = op("Transpose", attn + "/keys_t", f"present_k_{i}", perm=[0, 2, 1])
        scores = op("MatMul", attn + "/scores", to_heads(q), keys_t)
        # This specific pretrained checkpoint also scales by inverse layer index.
        factor = const(attn + "/scale", f32, [], [1 / (math.sqrt(head_dim) * (i + 1))])
        scaled = op("Mul", attn + "/scaled", scores, factor)
        masked = op("Add", attn + "/masked", scaled, "mask")
        probs = op("Softmax", attn + "/probs", masked, axis=-1)
        context = op("MatMul", attn + "/context", probs, f"present_v_{i}")
        sequence = op("Transpose", attn + "/sequence", context, perm=[1, 0, 2])
        merged = op("Reshape", attn + "/merged", sequence, "hidden_shape")
        x = op("Add", block + "/attn_residual", x, linear(merged, attn + ".c_proj"))

        mlp = block + ".mlp"
        g = linear(layer_norm(x, block + ".ln_2"), mlp + ".c_fc")
        squared = op("Mul", mlp + "/squared", g, g)
        cubed = op("Mul", mlp + "/cubed", squared, g)
        cubic_term = op("Mul", mlp + "/cubic_term", "gelu_cubic", cubed)
        inner = op("Add", mlp + "/inner", g, cubic_term)
        argument = op("Mul", mlp + "/argument", "sqrt_2_pi", inner)
        tanh = op("Tanh", mlp + "/tanh", argument)
        gate = op("Add", mlp + "/gate", "one", tanh)
        half_x = op("Mul", mlp + "/half_x", "half", g)
        gelu = op("Mul", mlp + "/gelu", half_x, gate)
        x = op("Add", block + "/mlp_residual", x, linear(gelu, mlp + ".c_proj"))

    last = op("Gather", "last_hidden", x, "last_index", axis=0)
    norm = layer_norm(last, "ln_f")
    logits = op("Gemm", "last_scores", norm, "wte.weight", transB=1)
    op("Squeeze", "logits", logits, "axis_zero")
    graph = helper.make_graph(nodes, "Stanford music-small-800k", inputs, outputs, initializers)
    return helper.make_model(graph, producer_name="motif-dialogue", ir_version=9,
                             opset_imports=[helper.make_opsetid("", 17)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    manifest = fingerprint(args.checkpoint)
    model = make_graph(checkpoint_tensors(args.checkpoint))
    graph_path = ROOT / "public/model/amt.onnx"
    manifest_path = ROOT / "src/model/manifest.json"
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_bytes(model.SerializeToString())
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
