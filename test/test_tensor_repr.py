import llaisys


def test_tensor_repr():
    tensor = llaisys.Tensor((2, 3), dtype=llaisys.DataType.I64)
    assert repr(tensor) == "<Tensor shape=(2, 3), dtype=I64, device=CPU:0>"

    vector = llaisys.Tensor((4,))
    assert repr(vector) == "<Tensor shape=(4,), dtype=F32, device=CPU:0>"
