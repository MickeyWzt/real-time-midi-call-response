"""Add pinned PEFT adapters to the v4 AMT graph (onnx 1.17, numpy, safetensors)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import load_file


ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = {
    "jazz": "85eebe6d4b51743c6c9338feeefdee6668712c5af8df93b89531fef5a8817f6f",
    "crd": "56e41471690fbdec937197ffe246fc87ddfe5e83ee743ad5187c7b9e38579a1e",
    "long": "cc9adcd398ee6a6b2f0d85b82c16bb7c8dd76029adcc258eed7fea14decc8ec5",
}


def load_adapter(directory, expected_hash):
    path = directory / "adapter_model.safetensors"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Unexpected adapter checkpoint in {directory}")
    config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    if (config["r"], config["lora_alpha"], config["fan_in_fan_out"], config["target_modules"]) != (8, 16, True, ["c_attn"]):
        raise ValueError("Unsupported LoRA configuration")
    tensors = load_file(path)
    if len(tensors) != 24:
        raise ValueError("Expected two tensors per transformer block")
    return tensors


def build(jazz, crd, long):
    graph = onnx.load(ROOT / "public/model/amt.onnx", load_external_data=False)
    adapters = [load_adapter(p, ADAPTERS[k]) for p,k in [(jazz,"jazz"), (crd,"crd"), (long,"long")]]
    graph.graph.input.append(helper.make_tensor_value_info("variant", TensorProto.INT32, []))
    # Only project vocabulary rows that the arrival-time sampler can see.
    graph.graph.input.append(helper.make_tensor_value_info("rows", TensorProto.INT32, ["choices"]))
    assert graph.graph.output[0].name == "logits"
    graph.graph.output[0].type.tensor_type.shape.dim[0].dim_param = "choices"
    nodes = []
    blocks = set()
    for node in graph.graph.node:
        if node.output[0] == "last_scores":
            assert node.op_type == "Gemm" and node.input[1] == "wte.weight"
            nodes.append(helper.make_node("Gather", ["wte.weight", "rows"], ["head_rows"], axis=0))
            node.input[1] = "head_rows"
        nodes.append(node)
        if node.op_type != "Gemm" or not node.output[0].endswith(".attn.c_attn/output"):
            continue
        output = node.output[0]
        prefix = output.split("/")[0]
        blocks.add(prefix)
        node.output[0] = prefix + "/base"
        for label, shape, scale in [("A", (8, 768), 1), ("B", (2304, 8), 2)]:
            key = f"base_model.model.transformer.{prefix}.lora_{label}.weight"
            matrices = [adapter[key] for adapter in adapters]
            if any(m.shape != shape or m.dtype != np.float32 or not np.isfinite(m).all() for m in matrices):
                raise ValueError(f"Unexpected values for {key}")
            # PEFT uses F.linear twice, so transpose both matrices for ONNX MatMul.
            # Index zero is the unmodified v4 projection. Scale B by alpha / rank.
            table = np.stack([np.zeros_like(matrices[0].T), *(m.T * scale for m in matrices)])
            name = prefix + "/" + label
            graph.graph.initializer.append(numpy_helper.from_array(table, name + "_all"))
            nodes.append(helper.make_node("Gather", [name + "_all", "variant"], [name], axis=0))
        low, delta = prefix + "/low", prefix + "/delta"
        nodes.extend([
            helper.make_node("MatMul", [node.input[0], prefix + "/A"], [low]),
            helper.make_node("MatMul", [low, prefix + "/B"], [delta]),
            helper.make_node("Add", [node.output[0], delta], [output]),
        ])
    if blocks != {f"h.{i}.attn.c_attn" for i in range(12)}:
        raise ValueError("Unexpected AMT attention graph")
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    onnx.save(graph, ROOT / "src/model/amt-variants.onnx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jazz", type=Path, required=True, help="round2_wjd/relation/final_adapter")
    parser.add_argument("--crd", type=Path, required=True, help="expressive_piano_v1/timing/step-280")
    parser.add_argument("--long", type=Path, required=True, help="expressive_piano_v1/balance/steady")
    args = parser.parse_args()
    build(args.jazz, args.crd, args.long)
