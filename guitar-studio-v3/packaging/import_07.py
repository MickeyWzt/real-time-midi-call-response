"""Copy only the instrument and example from the local Windows 07 release."""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "Fuyin-07-Windows-x64/"
SHA256 = "a52670f91e6b21e7d402a5f337783c22abfc9256ec447fd56651036a8dcaf33c"
FILES = (
    "assets/nylon.guitar", "assets/lift06.npz", "assets/touch06.npz",
    "assets/Shinyguitar-LICENSE.txt", "examples/phrase.wav",
)


def install(archive, root=ROOT):
    with archive.open("rb") as src:
        if file_digest(src, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected the original Fuyin-07-Windows-x64.zip")
        with ZipFile(src) as package:
            # Check for conflicts before writing any files. A preview 2 nylon
            # guitar may already be present. Never replace a custom instrument.
            pending = []
            for name in FILES:
                dest = root / name
                if dest.exists():
                    if dest.read_bytes() != package.read(PREFIX + name):
                        raise FileExistsError(f"Existing file differs: {dest}")
                else:
                    pending.append(name)
            for name in pending:
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                data = package.read(PREFIX + name)
                with dest.open("xb") as out:
                    out.write(data)
    print(f"Verified {len(FILES)} files, installed {len(pending)}.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    install(parser.parse_args().archive)
