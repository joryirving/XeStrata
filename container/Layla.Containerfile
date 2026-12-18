# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
FROM ghcr.io/joryirving/xestrata-rie@sha256:5a3fe07cdefe9c22f3b4dc4c9c79f52545f7b8e34e1742adab6d73687e6bb8ca
RUN dnf install -y --setopt=install_weak_deps=False hwloc-libs && dnf clean all
WORKDIR /usr/share/xestrata
ENV XESTRATA_GGUF_PY=/usr/share/xestrata/third_party/main/llama.cpp/gguf-py \
    XESTRATA_WATCHDOG_S=300 \
    XESTRATA_ENGINE_READY_S=3600
COPY container/serve-layla.py /usr/local/bin/serve-layla.py
ENTRYPOINT ["python3", "/usr/local/bin/serve-layla.py"]
CMD ["--help"]
