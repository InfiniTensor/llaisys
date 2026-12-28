import ctypes
import subprocess
import sys


def test_scalar_debug():
    # Capture the C++ stream and isolate a crash in the native debug printer.
    result = subprocess.run(
        [sys.executable, __file__, "--print-scalar"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "-37" in result.stdout.split()


if __name__ == "__main__":
    if "--print-scalar" in sys.argv:
        import llaisys

        scalar = llaisys.Tensor((), dtype=llaisys.DataType.I32)
        # Initialize CPU storage directly; Tensor.load is an assignment.
        ctypes.c_int32.from_address(scalar.data_ptr()).value = -37
        scalar.debug()
    else:
        test_scalar_debug()
