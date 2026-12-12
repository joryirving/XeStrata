#!/usr/bin/env python3
"""cpio newc from stdin -> dir argv[1], keeping only *.so files (real + symlinks)."""
import os
import stat
import sys

dest = sys.argv[1]
raw = sys.stdin.buffer.read()
os.makedirs(dest, exist_ok=True)
p = 0
while p + 110 <= len(raw) and raw[p:p + 6] == b"070701":
    h = raw[p:p + 110]
    F = lambda o, l: int(h[o:o + l], 16)
    mode, filesize, namesize = F(14, 8), F(54, 8), F(94, 8)
    name = raw[p + 110:p + 110 + namesize - 1].decode(errors="replace")
    p += 110 + namesize
    p = (p + 3) & ~3
    content = raw[p:p + filesize]
    p += filesize
    p = (p + 3) & ~3
    if name == "TRAILER!!!":
        break
    base = os.path.basename(name)
    if ".so" not in base:
        continue
    out = os.path.join(dest, base)
    if os.path.islink(out) or os.path.exists(out):
        os.remove(out)
    if stat.S_ISLNK(mode):
        os.symlink(content.decode(), out)
    else:
        with open(out, "wb") as f:
            f.write(content)
        os.chmod(out, 0o755)
