# The box's image: the official Python image, pinned to an exact build, plus numpy and pytest.
# The model's code imports numpy now and then, and the harness it was trained with had it.
# pytest runs a project's tests for `bonsai code`; it runs unittest-style tests as well.
# Built once by `bin/bonsai --box-setup`; the build is the only step that uses the internet.
FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
RUN pip install --no-cache-dir --only-binary=:all: --disable-pip-version-check numpy==2.5.5 pytest==9.2.0
