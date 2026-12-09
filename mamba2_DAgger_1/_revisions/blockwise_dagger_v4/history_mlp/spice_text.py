"""Platform-neutral storage and Linux staging of known SPICE text kernels."""
from pathlib import Path

SPICE_TEXT_NAMES=("kernels.txt","naif0012.tls","pck00011.tpc","gm_de440.tpc")


def linux_text_bytes(raw):
    # Fortran SPICELIB expects platform-native EOL even in comments. Restrict
    # normalization to text: never apply it to .bsp/.bpc/.bin/NetCDF files.
    if b"\x00" in raw:
        raise ValueError("binary NUL in SPICE text kernel")
    raw.decode("ascii")
    result=raw.replace(b"\r\n",b"\n").replace(b"\r",b"\n")
    return result if not result or result.endswith(b"\n") else result+b"\n"


def export_linux_kernel(source,destination):
    source,destination=Path(source),Path(destination)
    if source.name not in SPICE_TEXT_NAMES:
        raise ValueError("only named SPICE text kernels may be normalized")
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_bytes(linux_text_bytes(source.read_bytes()))
