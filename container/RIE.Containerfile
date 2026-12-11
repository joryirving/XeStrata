# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# RIE experimental image: the free-mode Intel SYCL engine built by .github/workflows/rie-image.yml,
# with the Intel GPU userspace (Level Zero loader + NEO/IGC) and the Python serve front-end.
# stage/ holds `cmake --install` output configured with -DSTRATA_PACKAGE=ON.
ARG BASE=docker.io/library/fedora:45
FROM ${BASE}
RUN dnf install -y --setopt=install_weak_deps=False \
      oneapi-level-zero intel-level-zero intel-opencl OpenCL-ICD-Loader \
      python3 python3-numpy python3-jinja2 python3-regex python3-pyyaml \
      python3-tqdm python3-requests python3-pillow python3-psutil python3-jsonschema \
      which curl \
    && dnf clean all
COPY stage/usr/lib/xestrata /usr/lib/xestrata
COPY stage/usr/share/xestrata /usr/share/xestrata
COPY stage/usr/bin/xestrata /usr/bin/xestrata
# The serve front-end takes an engine config JSON (exe, args, cwd); mounted by the workload.
ENTRYPOINT ["python3", "/usr/share/xestrata/serve/server.py", "--engine", "xestrata"]
CMD ["--help"]
