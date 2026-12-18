"""Restore the historical evidence archive without overwriting changed results."""

import argparse
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def restore(archive, output):
    output = Path(output).resolve()
    with zipfile.ZipFile(archive) as bundle:
        pending = []
        seen = set()
        # Preflight every member and collision before creating any output files.
        for member in bundle.infolist():
            name = PurePosixPath(member.filename)
            if (
                name.is_absolute()
                or ".." in name.parts
                or "\\" in member.filename
                or ":" in member.filename
            ):
                raise ValueError(f"Unsafe archive path: {member.filename}")
            target = (output / member.filename).resolve()
            if not target.is_relative_to(output) or target == output or target in seen:
                raise ValueError(f"Unsafe or duplicate target: {member.filename}")
            seen.add(target)
            if member.is_dir():
                continue
            data = bundle.read(member)
            if target.exists():
                if not target.is_file() or target.read_bytes() != data:
                    raise ValueError(
                        f"Existing result differs; choose a new --output: {target}"
                    )
            else:
                if any(p.exists() and not p.is_dir() for p in target.parents):
                    raise ValueError(f"Parent is not a directory: {target}")
                pending.append((target, data))
        for target, data in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation also protects files created after preflight.
            with target.open("xb") as stream:
                stream.write(data)
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "results/evidence.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "results/_work/restored")
    args = parser.parse_args()
    count = restore(args.archive, args.output)
    print(
        f"Restored {count} files into {args.output.resolve()}; matching existing files retained."
    )


if __name__ == "__main__":
    main()
