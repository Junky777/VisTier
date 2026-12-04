"""Fetch the pinned upstream MS-TCN++ implementation and its accompanying license."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen


COMMIT = "9d31fb3c23467b9ce3030d43b6d33a96869b6422"
DIGEST = "90d1aa702321e323602d75695b4460cdd3014faade5d2ee62bb0ec2303b2e61d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Local directory for the external dependency"
    )
    out = parser.parse_args().output
    url = f"https://raw.githubusercontent.com/sj-li/MS-TCN2/{COMMIT}"
    files = {}
    for name in ("model.py", "LICENSE"):
        with urlopen(f"{url}/{name}", timeout=45) as response:
            files[name] = response.read()
    if hashlib.sha256(files["model.py"].replace(b"\r\n", b"\n")).hexdigest() != DIGEST:
        raise ValueError("Upstream source failed verification")
    out.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        if (out / name).exists() and (out / name).read_bytes().replace(
            b"\r\n", b"\n"
        ) != content.replace(b"\r\n", b"\n"):
            raise FileExistsError(f"Existing file differs: {out/name}")
    for name, content in files.items():
        if not (out / name).exists():
            (out / name).write_bytes(content)
    print(f"MS-TCN++ {COMMIT} is ready in {out}")


if __name__ == "__main__":
    main()
