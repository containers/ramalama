import json
import struct

import pytest

from ramalama.model_inspect.gguf_parser import GGUFInfoParser


def write_gguf(path, tensor_types):
    # The inspector only reads the header and tensor descriptors, not tensor data.
    data = b"GGUF" + struct.pack("<IQQ", 3, len(tensor_types), 0)
    for index, tensor_type in enumerate(tensor_types):
        name = f"tensor{index}".encode()
        data += struct.pack("<Q", len(name)) + name
        data += struct.pack("<IQQIQ", 2, 32, 64, tensor_type, index * 128)
    path.write_bytes(data)


def test_inspect_rocmfp4_tensor_types(tmp_path):
    path = tmp_path / "model.gguf"
    write_gguf(path, [100, 101, 2])

    model = GGUFInfoParser.parse("model", "local", str(path))
    tensors = json.loads(model.serialize(json=True, all=True))["Tensors"]
    assert tensors == [
        {"name": "tensor0", "n_dimensions": 2, "dimensions": [32, 64], "type": "GGML_TYPE_Q4_0_ROCMFP4", "offset": 0},
        {
            "name": "tensor1",
            "n_dimensions": 2,
            "dimensions": [32, 64],
            "type": "GGML_TYPE_Q4_0_ROCMFP4_FAST",
            "offset": 128,
        },
        {"name": "tensor2", "n_dimensions": 2, "dimensions": [32, 64], "type": "GGML_TYPE_Q4_0", "offset": 256},
    ]


def test_inspect_unknown_tensor_type_still_fails(tmp_path):
    path = tmp_path / "model.gguf"
    write_gguf(path, [999])

    with pytest.raises(ValueError, match="999 is not a valid GGML_TYPE"):
        GGUFInfoParser.parse("model", "local", str(path))
