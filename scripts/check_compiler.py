"""Check the native toolchain used in the raw V6 replays."""
import ctypes
from pathlib import Path
import platform
import subprocess
import tempfile

def main():
    with tempfile.TemporaryDirectory() as work:
        target = Path(work) / "probe.so"
        flags = ["-mprefer-vector-width=512"] if platform.machine() == "x86_64" else []
        subprocess.run(
            ["g++", "-x", "c++", "-std=c++17", "-O3", "-march=native",
             *flags, "-fopenmp", "-fPIC", "-shared", "-", "-o", str(target)],
            input=b'#include <omp.h>\nextern "C" int probe() { return omp_get_max_threads(); }\n',
            check=True,
        )
        if ctypes.CDLL(str(target)).probe() < 1:
            raise RuntimeError("OpenMP runtime failed")
    print("C++17 and OpenMP probe passed.")

if __name__ == "__main__":
    main()
