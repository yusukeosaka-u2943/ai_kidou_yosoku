"""Generate an isolated History MLP server from the existing Fortran sources and build it.

No original source, executable, input, or experiment file is modified. Requires the
same Intel oneAPI / CMake / SPICELIB / MKL installation as the original project.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Unexpected original source for {label}: found {text.count(old)} matches")
    return text.replace(old, new, 1)


def generate(repo: Path, output: Path) -> dict:
    repo, output = repo.resolve(), output.resolve()
    source = output / "src"
    source.mkdir(parents=True, exist_ok=True)
    source_root = repo / "seimitsu_kidou"
    originals = {}
    for relative in [
        "seimitsu_kidou/kidoukeisan_tougou.f90",
        "Effect_Air/sub_rt_to_air_rho-v_for_tougou.f90",
        "seimitsu_kidou/CMakeLists.txt",
    ]:
        path = repo / relative
        originals[relative] = hashlib.sha256(path.read_bytes()).hexdigest()

    main = (source_root / "kidoukeisan_tougou.f90").read_text(encoding="utf-8-sig")
    main = replace_once(main, "program seimitsu_kidoukeisan\n", "program seimitsu_kidoukeisan\n"
                        "    use history_mlp_control, only: history_mlp_enabled, history_mlp_read_environment\n"
                        "    use history_mlp_server, only: run_history_mlp_server\n", "main imports")
    main = replace_once(main, "    call solver_DOPRI853(initial_StateVector)",
                        "    call history_mlp_read_environment()\n"
                        "    if (history_mlp_enabled) then\n"
                        "      call run_history_mlp_server(initial_StateVector, keisan_kikan_sec_TCG)\n"
                        "      stop\n"
                        "    end if\n"
                        "    call solver_DOPRI853(initial_StateVector)", "main server branch")
    (source / "kidoukeisan_tougou.f90").write_text(main, encoding="utf-8")

    air_path = repo / "Effect_Air/sub_rt_to_air_rho-v_for_tougou.f90"
    air = air_path.read_text(encoding="utf-8-sig")
    air = replace_once(air, "\nmodule mod_rt_to_air_rho_v\n", "\nmodule mod_rt_to_air_rho_v\n"
                       "    use history_mlp_control, only: history_mlp_enabled, history_mlp_scale, history_mlp_last_rho, history_mlp_last_effective\n", "density imports")
    old = "if (use_dtm_density_scale) out_rho_kgm3=out_rho_kgm3*dtm_density_scale_S"
    if air.count(old) != 2:
        raise ValueError("Expected exactly two original DTM density scale sites")
    air = air.replace(old, "if (history_mlp_enabled) then\n"
                      "    history_mlp_last_rho=out_rho_kgm3\n"
                      "    out_rho_kgm3=out_rho_kgm3*history_mlp_scale\n"
                      "    history_mlp_last_effective=out_rho_kgm3\n"
                      "else\n    " + old + "\nend if")
    # Capture existing DTM local-time and weather values at this state/time.
    air = air.replace("history_mlp_last_effective\n", "history_mlp_last_effective, history_mlp_features\n", 1)
    capture = """    if (history_mlp_enabled) then
      history_mlp_features = [localhour_dtm, f107, &
        hairetsu_ap_3h(idx_3h)*(1d0-frac_3h)+hairetsu_ap_3h(idx_3h+1)*frac_3h, &
        hairetsu_ap_avg(idx_1d), sec_of_day_ut1, geo_keido_deg_dtm, &
        hairetsu_1day_sec_TCG(idx_1d), hairetsu_1day_sec_TCG(idx_1d+1), &
        hairetsu_3h_sec_TCG(idx_3h), hairetsu_3h_sec_TCG(idx_3h+1), frac_1d, frac_3h]
    end if
"""
    import re as _re
    air, count = _re.subn(r"(?m)^(\s*call get_dtm2020\()", lambda m: capture + m.group(1), air)
    if count != 2:
        raise ValueError("expected two DTM feature capture sites")
    # Original saved forward-search indices are unsafe when a candidate or baseline
    # is replayed from an earlier time. Keep identical interpolation, search from start.
    for index, lower in [("last_idx_1d", "idx_1d_min"), ("last_idx_1d_dtm", "idx_1d_min"),
                         ("last_idx_3h", "idx_3h_min")]:
        air = air.replace(f"max({lower}, {index} - 1)", lower)
    (source / air_path.name).write_text(air, encoding="utf-8")
    for name in ("history_mlp_control.f90", "history_mlp_server.f90"):
        shutil.copy2(HERE / name, source / name)

    cmake = (source_root / "CMakeLists.txt").read_text(encoding="utf-8-sig")
    # Build data stays in the original directory and is copied by the Python adapter
    # into per-case work directories. Avoid copying large model data during configure.
    first = cmake.index("# --- 4. データファイルのコピー")
    last = cmake.index("#MKLを使うときは以下も実行する。", first)
    cmake = cmake[:first] + cmake[last:]
    cmake = cmake.replace("${CMAKE_CURRENT_SOURCE_DIR}", source_root.as_posix())
    cmake = replace_once(cmake, (source_root / "kidoukeisan_tougou.f90").as_posix(),
                         (source / "kidoukeisan_tougou.f90").as_posix(), "CMake main source")
    cmake = replace_once(cmake, source_root.as_posix() + "/../Effect_Air/" + air_path.name,
                         (source / air_path.name).as_posix(), "CMake density source")
    cmake = replace_once(cmake, "add_executable(my_program ${ALL_SRCS})",
                         'add_executable(my_program ${ALL_SRCS} "' +
                         (source / "history_mlp_control.f90").as_posix() + '" "' +
                         (source / "history_mlp_server.f90").as_posix() + '")', "CMake driver sources")
    # Original CMake already uses Debug /fp:strict and the original DOP853 tolerance.
    (source / "CMakeLists.txt").write_text(cmake, encoding="utf-8")
    # Record the unchanged physics/integrator sources too, including SOFA's glob.
    for raw in re.findall(r"C:/[^\r\n\s\"()]+\.(?:f90|F90|for)", cmake):
        path = Path(raw).resolve()
        if path.is_file() and path.is_relative_to(repo):
            originals[path.relative_to(repo).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (repo / "sofa/20231011/f77/src").glob("*.for"):
        originals[path.relative_to(repo).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"original_repository": str(repo), "generated_source": str(source),
                "original_sha256": originals, "frame": "GCRF", "time_scale": "TCG",
                "position_unit": "km", "velocity_unit": "km/s", "density_unit": "kg/m^3",
                "rtol": 1e-10, "atol": 1e-10,
                "generated_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in source.iterdir() if p.is_file()},
                "feature_protocol": "dtm-current-state-19-v3",
                "dense_protocol": "constant-S-sampled-reset-v2",
                "branch_reset": "fresh-dop853-per-second-v1",
                "sample_interval_sec": 1, "control_interval_sec": 50,
                "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "patches": ["stdin server branch before original solver",
                            "raw DTM capture and interval scale in two DTM branches",
                            "weather index search from beginning for replay safety",
                            "BLOCK batching with fresh DOP853 per original one-second interval",
                            "runtime BLOCK capability handshake 2 1 50"]}
    (output / "build_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.home() / "Desktop/kidou_seimitsu_keisan")
    parser.add_argument("--output", type=Path, help="Build directory (ASCII path required by Intel's linker)")
    parser.add_argument("--setvars", type=Path, default=Path(r"C:\Program Files (x86)\Intel\oneAPI\setvars.bat"))
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--build-type", choices=["Debug", "Release"], default="Debug")
    args = parser.parse_args()
    if args.output is None:
        args.output = HERE.parent / "native_build"
        if not str(args.output).isascii():
            args.output = args.repo / "history_mlp_native_build"
            print(f"Intel linker requires an ASCII build path; using {args.output}")
    if not args.generate_only and not str(args.output.resolve()).isascii():
        raise ValueError("Intel linker cannot write PDB files in this Unicode path; use --output with an ASCII path")
    manifest = generate(args.repo, args.output)
    output = args.output.resolve()
    manifest["build_type"] = args.build_type
    (output / "build_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.generate_only:
        print(output / "src")
        return 0
    if os.name != "nt":
        raise RuntimeError("The original project links Windows Intel/SPICELIB libraries; build on Windows")
    if not args.setvars.is_file():
        raise FileNotFoundError(f"Intel oneAPI environment script not found: {args.setvars}")
    cmake = shutil.which("cmake")
    if not cmake:
        raise FileNotFoundError("cmake is not on PATH")
    # This command file performs only environment setup and compiler operations.
    # Quote paths and reject CMD metacharacters before putting them into command text.
    for path in (args.setvars, output, Path(cmake)):
        if any(c in str(path) for c in '%!&|<>^\r\n'):
            raise ValueError(f"Unsupported CMD metacharacter in build path: {path}")
    command = output / "build.cmd"
    command.write_text(
        '@echo off\nchcp 65001 > nul\n'
        f'call "{args.setvars}" > "{output / "environment.log"}" 2>&1\n'
        'if errorlevel 1 exit /b %errorlevel%\n'
        f'"{cmake}" -S "{output / "src"}" -B "{output / "build"}" '
        f'-G "NMake Makefiles" -DCMAKE_Fortran_COMPILER=ifx -DCMAKE_BUILD_TYPE={args.build_type} '
        f'> "{output / "configure.log"}" 2>&1\n'
        'if errorlevel 1 exit /b %errorlevel%\n'
        f'"{cmake}" --build "{output / "build"}" > "{output / "build.log"}" 2>&1\n'
        'exit /b %errorlevel%\n', encoding="utf-8")
    result = subprocess.run([os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", str(command)], cwd=output)
    if result.returncode:
        print(f"Build failed ({result.returncode}); inspect {output / 'configure.log'} and {output / 'build.log'}", file=sys.stderr)
        return result.returncode
    exe = output / "build/my_program.exe"
    print(exe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
