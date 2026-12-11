# Docker deployment

The default maintained definition is [deployment/docker/README.md](../deployment/docker/README.md).
Root compose.yaml, docker/Dockerfile, docker/versions.env and requirements.lock forward to their canonical files; they are compatibility paths, not separate defaults.
Optional provider manifests/build helpers remain under docker/ because tools/tests and third-party build metadata reference them. Docker/image/GPU execution has not occurred in this cleanup.
