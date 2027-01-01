"""Unpack the data archives in place. Needs only the Python standard library.

  python unpack_data.py                      # results/*/data.zip in this repository
  python unpack_data.py path/to/downloads    # also study1_lineages.zip, study2_replies.zip, study2_monitor_scores.zip

Existing files are kept unless --overwrite is given."""
import glob
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))


def unpack(path, dest, overwrite):
    n = 0
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            out = os.path.realpath(os.path.join(dest, i.filename))
            if not out.startswith(os.path.realpath(dest) + os.sep):
                raise ValueError(f"unsafe path in {path}: {i.filename}")
            if i.filename != "CANARY.txt" and (overwrite or not os.path.exists(out)):
                z.extract(i, dest)
                n += 1
    print(f"{path}: {n} files")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--overwrite"]
    ow = "--overwrite" in sys.argv
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "*", "data.zip"))):
        unpack(p, os.path.dirname(p), ow)
    for d in args:
        for name in ("study1_lineages.zip", "study2_replies.zip", "study2_monitor_scores.zip"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                unpack(p, ROOT, ow)
