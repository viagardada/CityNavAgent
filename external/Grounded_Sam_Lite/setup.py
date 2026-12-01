"""Build the migrated GroundingDINO sources against the active PyTorch/CUDA."""
from pathlib import Path
import sysconfig

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

root = Path(__file__).resolve().parent
csrc = root / "groundingdino/models/GroundingDINO/csrc"
nvidia_includes = sorted((Path(sysconfig.get_path("purelib")) / "nvidia").glob("*/include"))
if CUDA_HOME is None:
    raise RuntimeError("Activate the environment containing CUDA nvcc before building.")

setup(
    name="groundingdino",
    version="0.1.0",
    packages=find_packages(),
    ext_modules=[CUDAExtension(
        "groundingdino._C",
        sources=[str(path) for path in sorted(csrc.rglob("*.cpp")) + sorted(csrc.rglob("*.cu"))],
        include_dirs=[str(csrc), str(Path(CUDA_HOME) / "targets/x86_64-linux/include"),
                      *(str(path) for path in nvidia_includes)],
        define_macros=[("WITH_CUDA", None)],
        extra_compile_args={"cxx": [], "nvcc": [
            "-DCUDA_HAS_FP16=1", "-D__CUDA_NO_HALF_OPERATORS__",
            "-D__CUDA_NO_HALF_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__",
        ]},
    )],
    cmdclass={"build_ext": BuildExtension},
)
