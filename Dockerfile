# Runs `make reproduce` from a clean environment. Everything it writes goes under data/, models/,
# results/ and viewer/: mount results/ and viewer/ to keep the outputs and data/ to skip the
# download on a second run.
FROM python:3.11-slim-trixie

# lightgbm's Linux wheel loads the system OpenMP runtime, which slim images leave out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends make libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.10.10 /uv /bin/uv

# The image already has Python 3.11; without this uv would download its own copy.
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

# Dependencies go in their own layer so a source change doesn't reinstall them.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-install-project

COPY . .
RUN uv sync --locked

CMD ["make", "reproduce"]
