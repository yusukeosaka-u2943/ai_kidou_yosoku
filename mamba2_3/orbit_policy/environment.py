"""Record the execution environment without inferring unavailable GPU support."""
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
import sys

import numpy as np

from .io import write_json


def inspect_environment(path=None):
    import psutil
    import torch
    packages = {}
    for name in ("numpy", "scipy", "torch", "mamba-ssm", "causal-conv1d", "triton", "netCDF4", "pandas"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu = []
    if torch.cuda.is_available():
        gpu = [dict(index=i, name=torch.cuda.get_device_name(i),
                    memory_bytes=torch.cuda.get_device_properties(i).total_memory)
               for i in range(torch.cuda.device_count())]
    compiler = shutil.which("ifx") or shutil.which("gfortran")
    compiler_version = None
    if compiler:
        try:
            p = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=10)
            compiler_version = (p.stdout + p.stderr)[:2000]
        except (OSError, subprocess.TimeoutExpired) as exc:
            compiler_version = str(exc)
    result = dict(os=platform.platform(), machine=platform.machine(), python=sys.version,
                  executable=sys.executable, cpu=platform.processor(), logical_cpus=os.cpu_count(),
                  physical_cpus=psutil.cpu_count(logical=False), memory_bytes=psutil.virtual_memory().total,
                  available_memory_bytes=psutil.virtual_memory().available,
                  packages=packages, torch_version=torch.__version__, cuda_build=torch.version.cuda,
                  cuda_available=torch.cuda.is_available(), torch_visible_gpus=gpu,
                  gpu_hardware_note="Empty torch-visible list does not prove absence of physical GPU hardware",
                  mamba_ssm_import_available=bool(importlib.util.find_spec("mamba_ssm")),
                  compiler_on_path=compiler, compiler_version=compiler_version,
                  cmake=shutil.which("cmake"), nvidia_smi=shutil.which("nvidia-smi"))
    if path is not None:
        write_json(path, result)
    return result
