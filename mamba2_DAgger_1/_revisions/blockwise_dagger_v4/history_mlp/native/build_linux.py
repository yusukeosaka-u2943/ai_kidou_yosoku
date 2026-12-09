"""Generate/build the signed controller on Ubuntu x86_64 with GNU Fortran.

All original physics sources stay untouched. NAIF Linux sources, SOFA and the
orbit solver are compiled by the same compiler. No Windows object/library is used.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

if __package__:
    from .build_native import generate as generate_bridge
else:
    from build_native import generate as generate_bridge

import hashlib


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect_sources(repo):
    """Read the original ALL_SRCS lists, retaining only uncommented source paths."""
    repo = Path(repo).resolve()
    source_root = repo/"seimitsu_kidou"
    cmake = (source_root/"CMakeLists.txt").read_text(encoding="utf-8-sig")
    clean = "\n".join(line.split("#",1)[0] for line in cmake.splitlines())
    groups = dict(re.findall(r"set\((\w+)\s+(.*?)\)",clean,re.S))
    names = re.findall(r"\$\{(\w+_SOURCES)\}",groups["ALL_SRCS"])
    paths = []
    for name in names:
        for token in groups[name].split():
            prefix = "${CMAKE_CURRENT_SOURCE_DIR}/"
            if not token.startswith(prefix):
                raise ValueError(f"unrecognized source expression: {token}")
            path = (source_root/token[len(prefix):]).resolve()
            if not path.is_relative_to(repo) or not path.is_file():
                raise ValueError(f"missing/outside-repository source: {path}")
            if path not in paths:
                paths.append(path)
    sofa = sorted((repo/"sofa/20231011/f77/src").glob("*.for"))
    if not sofa:
        raise ValueError("original SOFA Fortran sources are missing")
    return paths,sofa


def check_no_mkl_calls(paths):
    # Windows links oneMKL, but the current active sources use intrinsic MATMUL
    # and SOFA routines. Refuse newly introduced external BLAS/MKL calls rather
    # than quietly dropping a required dependency.
    pattern = re.compile(r"\buse\s*(?:::)?\s*(blas95|lapack95|mkl\w*)\b|\bcall\s+(?:[sdcz]gemm|gemm|getrf|getri)\b",re.I)
    for path in paths:
        for line in path.read_text(encoding="utf-8-sig",errors="replace").splitlines():
            if line.lstrip().startswith("!"):
                continue
            if pattern.search(line.split("!",1)[0]):
                raise ValueError(f"external BLAS/MKL call requires explicit Linux linkage: {path}")


def quoted(path):
    value = Path(path).resolve().as_posix()
    if any(ch in value for ch in ('"',';','$','\n','\r')):
        raise ValueError(f"unsupported CMake metacharacter in path: {path}")
    return '"'+value+'"'


def generate_linux(repo,output,spice_root):
    repo,output,spice_root = (Path(p).resolve() for p in (repo,output,spice_root))
    sources,sofa = collect_sources(repo)
    check_no_mkl_calls(sources)
    platform_file = spice_root/"src/spicelib/zzplatfm.f"
    if not platform_file.is_file() or not re.search(r"ATTCPY\s*\(IDXOS\)\s*=\s*'LINUX'",platform_file.read_text(errors="replace"),re.I):
        raise ValueError("--spice-root must be the NAIF Linux/GNU Fortran Toolkit, not the Windows Toolkit")
    spice = sorted((spice_root/"src/spicelib").glob("*.f"))
    support = sorted((spice_root/"src/support").glob("*.f"))
    brief = sorted((spice_root/"src/brief").glob("*.f"))
    brief_main = spice_root/"src/brief/brief.pgm"
    if not spice or not support or not brief_main.is_file():
        raise ValueError("incomplete NAIF source distribution: spicelib, support and brief required")
    manifest = generate_bridge(repo,output)
    generated = output/"src"
    replacement = {
        repo/"seimitsu_kidou/kidoukeisan_tougou.f90":generated/"kidoukeisan_tougou.f90",
        repo/"Effect_Air/sub_rt_to_air_rho-v_for_tougou.f90":generated/"sub_rt_to_air_rho-v_for_tougou.f90",
    }
    orbit = [replacement.get(p,p) for p in sources]+[
        generated/"history_mlp_control.f90",generated/"history_mlp_server.f90"]
    # Source .pgm files are fixed-form Fortran; use a .f copy so GNU's driver
    # recognizes the language without relying on a nonstandard extension.
    shutil.copy2(brief_main,generated/"brief_main.f")
    cmake = """cmake_minimum_required(VERSION 3.20)
project(history_mlp_linux LANGUAGES Fortran)
if(NOT CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
  message(FATAL_ERROR "This Linux build uses one GNU Fortran compiler for orbit, SOFA and NAIF. Select gfortran.")
endif()
set(CMAKE_Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod")
file(MAKE_DIRECTORY "${CMAKE_Fortran_MODULE_DIRECTORY}")
add_library(naif_spice STATIC
@SPICE@
)
add_library(naif_support STATIC
@SUPPORT@
)
add_library(sofa_legacy STATIC
@SOFA@
)
add_executable(brief
@BRIEF@
)
set_target_properties(brief PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(brief PRIVATE @BRIEF_INCLUDE@)
target_include_directories(naif_spice PRIVATE @SPICE_INCLUDE@)
target_include_directories(naif_support PRIVATE @SUPPORT_INCLUDE@)
target_link_libraries(brief PRIVATE naif_support naif_spice)
add_executable(my_program
@ORBIT@
)
set_target_properties(my_program PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(my_program PRIVATE "${CMAKE_Fortran_MODULE_DIRECTORY}")
target_link_libraries(my_program PRIVATE sofa_legacy naif_spice)
# Fixed-form legacy comments may contain C-style comment markers (e.g. unitp.f).
# Ninja must scan/compile these files without invoking the C preprocessor.
set_target_properties(naif_spice naif_support brief sofa_legacy PROPERTIES Fortran_PREPROCESS OFF)
# DOP853 and NRLMSIS .F90 sources still require their conditional macros.
set_target_properties(my_program PROPERTIES Fortran_PREPROCESS ON)
# Keep default INTEGER=4 and REAL kinds. No -fdefault-integer-8 or fast math.
foreach(tgt naif_spice naif_support brief)
  target_compile_options(${tgt} PRIVATE -O0 -std=legacy -fno-fast-math -ffp-contract=off -Wno-character-truncation)
  if(CMAKE_Fortran_COMPILER_VERSION VERSION_GREATER_EQUAL 10)
    target_compile_options(${tgt} PRIVATE -fallow-argument-mismatch)
  endif()
endforeach()
# Match NAIF's distributed build recipe for the two overlapping-memory movers.
set_source_files_properties(@MOVED@ @MOVEI@ PROPERTIES COMPILE_OPTIONS "-O2")
foreach(tgt sofa_legacy my_program)
  target_compile_options(${tgt} PRIVATE -fno-fast-math -ffp-contract=off -fprotect-parens)
endforeach()
target_compile_options(my_program PRIVATE -cpp -ffree-line-length-none -std=legacy)
if(CMAKE_Fortran_COMPILER_VERSION VERSION_GREATER_EQUAL 10)
  target_compile_options(my_program PRIVATE -fallow-argument-mismatch)
endif()
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  target_compile_options(my_program PRIVATE -O0 -g -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow)
else()
  # Release still honors finite-value checks and strict floating-point semantics.
  target_compile_options(my_program PRIVATE -O2 -fbacktrace -ffpe-trap=invalid,zero,overflow)
endif()
"""
    for name,paths in (("SPICE",spice),("SUPPORT",support),("SOFA",sofa),
                       ("BRIEF",brief+[generated/"brief_main.f"]),("ORBIT",orbit)):
        cmake = cmake.replace('@'+name+'@',"\n".join("  "+quoted(p) for p in paths))
    cmake = cmake.replace("@BRIEF_INCLUDE@",quoted(spice_root/"src/brief"))
    for tag,relative in (("SPICE_INCLUDE","src/spicelib"),("SUPPORT_INCLUDE","src/support"),
                         ("MOVED","src/spicelib/moved.f"),("MOVEI","src/spicelib/movei.f")):
        cmake = cmake.replace('@'+tag+'@',quoted(spice_root/relative))
    (generated/"CMakeLists.txt").write_text(cmake,encoding="utf-8")
    manifest.update(linux_builder_sha256=sha256(Path(__file__)),platform="Linux x86_64",compiler_family="GNU Fortran",external_math_library="none; active source audited",
                    spice_source_root=str(spice_root),floating_point="no-fast-math; fp-contract=off; finite checks retained",
                    original_sha256={p.relative_to(repo).as_posix():sha256(p) for p in sources+sofa+[repo/"seimitsu_kidou/CMakeLists.txt"]},
                    naif_source_sha256={p.relative_to(spice_root).as_posix():sha256(p) for p in spice+support+brief+[brief_main]},
                    generated_sha256={p.name:sha256(p) for p in generated.iterdir() if p.is_file()})
    (output/"build_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--spice-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--compiler",default="gfortran")
    parser.add_argument("--build-type",choices=("Debug","Release"),default="Debug")
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--generate-only",action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    from orbit_policy.contracts import ensure_output_path, RAID_NAMESPACE
    output = ensure_output_path(args.output)
    if not output.is_relative_to(RAID_NAMESPACE):
        parser.error("v3 Linux build output must be inside the configured RAID namespace")
    if output in (args.repo.resolve(),args.repo.resolve()/"seimitsu_kidou/build",args.repo.resolve()/"model_a_native_build"):
        parser.error("use a separate Linux build output directory")
    manifest = generate_linux(args.repo,output,args.spice_root)
    manifest["build_type"] = args.build_type
    (output/"build_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    if args.generate_only:
        print(output/"src/CMakeLists.txt")
        return
    if sys.platform != "linux":
        raise RuntimeError("Linux build must run on Linux; --generate-only can run on Windows")
    compiler,cmake = shutil.which(args.compiler),shutil.which("cmake")
    if not compiler or not cmake:
        raise RuntimeError("Install GNU Fortran and CMake before building")
    generator = "Ninja" if shutil.which("ninja") else "Unix Makefiles"
    commands = [
        [cmake,"-S",str(output/"src"),"-B",str(output/"build"),"-G",generator,
         "-DCMAKE_Fortran_COMPILER="+compiler,"-DCMAKE_BUILD_TYPE="+args.build_type],
        [cmake,"--build",str(output/"build"),"--parallel",str(args.jobs)],
    ]
    for command,log in zip(commands,("configure.log","build.log")):
        with (output/log).open("w",encoding="utf-8") as stream:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
    manifest["compiler_version"] = subprocess.check_output([compiler,"--version"],text=True)
    manifest["executable_sha256"] = sha256(output/"build/my_program")
    manifest["brief_sha256"] = sha256(output/"build/brief")
    (output/"build_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    print(output/"build/my_program")


if __name__ == "__main__":
    main()
