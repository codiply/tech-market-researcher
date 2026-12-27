"""Helpers for the agent's deep agents backend."""

import asyncio
import base64
import importlib.metadata
import logging
import shlex
import threading
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

from deepagents.backends import BackendProtocol, CompositeBackend, FilesystemBackend
from deepagents.backends.protocol import ExecuteResponse, FileDownloadResponse, FileUploadResponse
from kubernetes.client.exceptions import ApiException
from langchain_kubernetes import KubernetesProvider, KubernetesProviderConfig, KubernetesSandbox
from langchain_kubernetes.backends.protocol import KubernetesBackendProtocol
from langchain_kubernetes.backends.raw import RawK8sBackend
from websocket import WebSocketException

from tech_market_researcher.core.common import AsyncReleasableResource
from tech_market_researcher.core.configuration import (
    AgentBackendConfig,
    AgentBackendKind,
    FilesystemBackendConfig,
    SandboxBackendConfig,
)
from tech_market_researcher.core.constants import (
    AGENT_BACKEND_MAX_FILE_SIZE_MB,
    K8S_EXEC_MAX_ATTEMPTS,
    K8S_EXEC_RETRY_BACKOFF_SECONDS,
)
from tech_market_researcher.core.errors import AgentBackendError

logger = logging.getLogger(__name__)


def delete_backend_path(backend: BackendProtocol, path: str) -> None:
    """Recursively delete an existing path in the backend, tolerating an absent path.

    Raises NotImplementedError if the backend does not support deletion; the agent requires
    a backend that does.
    """
    try:
        result = backend.delete(path)
    except NotImplementedError as exc:
        msg = f"backend {type(backend).__name__} does not support delete; an agent backend must support deletion"
        raise AgentBackendError(msg) from exc
    if result.error and "not found" not in result.error.lower():
        msg = f"failed to delete {path} in the backend: {result.error}"
        raise AgentBackendError(msg)
    if not result.error:
        logger.info("Removed backend path %s", path)


# Versions of langchain-kubernetes whose raw-mode upload (backends/raw_transport.upload_files_tar)
# never closes the pod's stdin after writing the tar archive, so the pod-side `base64 -d | tar`
# waits for EOF forever and the upload blocks until the exec timeout. Fix once a release
# addresses it: remove this workaround (K8sSandbox, _disable_buggy_kubernetes_upload, this set).
_K8S_BUGGY_UPLOAD_VERSIONS = {"0.4.0"}

# The shell command line is passed as a single exec argument, capped at 128 KB
# (MAX_ARG_STRLEN), so each chunk stays well under it.
_UPLOAD_CHUNK_CHARS = 65536


def _describe_kubernetes_exception(exc: Exception) -> str:
    """Format a kubernetes/websocket exception including the fields its repr hides."""
    details = ", ".join(f"{name}={getattr(exc, name)!r}" for name in ("status", "reason", "body") if hasattr(exc, name))
    return f"{type(exc).__name__}({details})" if details else f"{type(exc).__name__}: {exc}"


class K8sSandbox(KubernetesSandbox):
    """KubernetesSandbox with a working upload path on versions where the native one is broken.

    The inherited fallback is unusable (BaseSandbox.upload_files is abstract), so when the
    native upload raises (it is disabled on known-buggy versions, see
    _disable_buggy_kubernetes_upload) each file is transferred as base64 via execute: the
    encoded payload is written to a temp file, decoded in place, and the temp file removed.

    Also hardens the exec path against transport cross-wiring: the library's stream() helper
    monkey-patches the backend's shared API client while an exec websocket is open, so concurrent
    execs (or an exec interleaved with the REST patch that records last activity) can get routed
    through the wrong transport. Every call that goes through the exec websocket is therefore
    serialized, and transient transport failures are retried with backoff; kubernetes exceptions
    are re-raised as AgentBackendError carrying the status/reason/body their repr hides.
    """

    def __init__(self, *, backend: KubernetesBackendProtocol) -> None:
        super().__init__(backend=backend)
        self._exec_lock = threading.Lock()

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        with self._exec_lock:
            return self._execute_with_retry(command, timeout)

    async def aexecute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        return await asyncio.to_thread(self.execute, command, timeout=timeout)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        with self._exec_lock:
            return super().download_files(paths)

    def _execute_with_retry(self, command: str, timeout: int | None) -> ExecuteResponse:
        """Run the backend's execute, retrying transport failures; each attempt re-establishes
        the exec websocket."""
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._backend.execute(command, timeout=timeout)
            except (ApiException, WebSocketException) as exc:
                if attempt >= K8S_EXEC_MAX_ATTEMPTS:
                    msg = (
                        f"kubernetes exec failed after {attempt} attempt(s): " f"{_describe_kubernetes_exception(exc)}"
                    )
                    raise AgentBackendError(msg) from exc
                logger.warning(
                    "Kubernetes exec transport failure (attempt %d/%d), retrying: %s",
                    attempt,
                    K8S_EXEC_MAX_ATTEMPTS,
                    _describe_kubernetes_exception(exc),
                )
                time.sleep(K8S_EXEC_RETRY_BACKOFF_SECONDS)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        try:
            with self._exec_lock:
                return self._backend.upload_files(files)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.warning("Kubernetes upload unavailable; transferring files as base64 over execute")
            return [self._upload_file_via_execute(path, content) for path, content in files]

    def _upload_file_via_execute(self, path: str, content: bytes) -> FileUploadResponse:
        payload = base64.b64encode(content).decode("ascii")
        temp_path = f"{path}.b64"
        first = True
        # max(..., 1) so an empty payload still creates the temp file.
        for start in range(0, max(len(payload), 1), _UPLOAD_CHUNK_CHARS):
            chunk = payload[start : start + _UPLOAD_CHUNK_CHARS]
            command = f"printf '%s' {shlex.quote(chunk)} "
            command += f"> {shlex.quote(temp_path)}" if first else f">> {shlex.quote(temp_path)}"
            if first:
                command = f'mkdir -p "$(dirname {shlex.quote(path)})" && {command}'
                first = False
            result = self.execute(command)
            if isinstance(result, ExecuteResponse) and result.exit_code not in (0, None):
                return self._upload_error(path, result)
        result = self.execute(
            f"base64 -d {shlex.quote(temp_path)} > {shlex.quote(path)} && rm {shlex.quote(temp_path)}"
        )
        if isinstance(result, ExecuteResponse) and result.exit_code not in (0, None):
            return self._upload_error(path, result)
        return FileUploadResponse(path=path, error=None)

    @staticmethod
    def _upload_error(path: str, result: ExecuteResponse) -> FileUploadResponse:
        return FileUploadResponse(path=path, error=f"base64 upload failed (exit {result.exit_code}): {result.output}")


def _disabled_raw_upload_files(self: RawK8sBackend, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
    raise AgentBackendError(
        "kubernetes raw upload disabled: known stdin EOF bug in the installed langchain-kubernetes version"
    )


def _disable_buggy_kubernetes_upload() -> None:
    """Make the raw-mode upload raise instead of hanging, on known-buggy versions.

    K8sSandbox catches the raised exception and transfers files as base64 over execute,
    which is unaffected by the bug. No-op once a fixed version is installed, so this
    self-disables.
    """
    version = importlib.metadata.version("langchain_kubernetes")
    if version not in _K8S_BUGGY_UPLOAD_VERSIONS:
        return
    if RawK8sBackend.upload_files is _disabled_raw_upload_files:
        return  # Already patched by an earlier call in this process.

    RawK8sBackend.upload_files = _disabled_raw_upload_files  # type: ignore[method-assign]
    logger.warning(
        "langchain-kubernetes %s raw upload is disabled (stdin EOF bug); "
        "file uploads will use the base64-via-execute fallback",
        version,
    )


def build_agent_backend(
    backend_config: AgentBackendConfig,
    memory_routes: dict[str, BackendProtocol],
) -> tuple[BackendProtocol, Sequence[AsyncReleasableResource]]:
    """Build the agent backend selected by backend_config.

    `memory_routes` are the `/memories/` routes mounted on the composite backend (see
    core/memory.py); they are merged into the backend's composite so memory paths route to the
    memory backends while everything else uses the selected backend. Pass an empty dict to leave
    the backend untouched.

    Returns the backend together with any async resources that must be released when the
    agent shuts down (the filesystem backend releases nothing; the sandbox backend releases
    its sandbox pod).
    """
    if backend_config.kind is AgentBackendKind.FILESYSTEM:
        return _build_filesystem_backend(backend_config.filesystem, memory_routes), ()
    return _build_sandbox_backend(backend_config.sandbox, memory_routes)


def _build_filesystem_backend(
    config: FilesystemBackendConfig,
    memory_routes: dict[str, BackendProtocol],
) -> BackendProtocol:
    """Build the on-disk filesystem backend, wrapped in a composite when memory routes are present."""
    logger.info("Building filesystem backend with root %s", config.root_dir)
    backend: BackendProtocol = FilesystemBackend(
        root_dir=config.root_dir,
        virtual_mode=True,
        max_file_size_mb=AGENT_BACKEND_MAX_FILE_SIZE_MB,
    )
    if memory_routes:
        logger.info("Routing %d memory route(s) through the composite backend", len(memory_routes))
        return CompositeBackend(default=backend, routes=memory_routes)
    return backend


def _delete_sandbox_pods_matching(provider: KubernetesProvider, labels: dict[str, str]) -> None:
    """Best-effort delete of the sandbox pods carrying the given labels.

    Called when sandbox creation fails or is interrupted, so the pod the failed call
    created is not left behind. The labels are run-unique, so only a pod this run
    created can match; pods of other running agents are never touched.
    """
    try:
        response = provider.list(labels=labels)
    except Exception:  # pylint: disable=broad-exception-caught
        logger.warning("Failed to list sandbox pods after a failed sandbox creation", exc_info=True)
        return
    for sandbox in response.sandboxes:
        provider.delete(sandbox_id=sandbox.id)


def _delete_stale_sandbox_pods(provider: KubernetesProvider, max_idle_hours: float) -> None:
    """Best-effort delete of managed sandbox pods idle for longer than max_idle_hours.

    Runs at agent startup: a process that crashed or was terminated never releases its sandbox
    pod, so each start clears out the leftovers of earlier runs. Idle time is measured from
    the pod's last execute(), falling back to its creation time, so a pod of a still-running
    agent is only touched once it has been idle for the whole threshold.
    """
    try:
        response = provider.list()
    except Exception:  # pylint: disable=broad-exception-caught
        logger.warning("Failed to list sandbox pods for the stale pod cleanup", exc_info=True)
        return
    now = datetime.now(timezone.utc)
    deleted = 0
    for sandbox in response.sandboxes:
        try:
            last_activity = datetime.fromisoformat(sandbox.last_activity or sandbox.created_at)
            idle_duration = now - last_activity
        except TypeError, ValueError:
            continue  # No usable timestamp; skip rather than risk deleting an active pod.
        if idle_duration <= timedelta(hours=max_idle_hours):
            continue
        provider.delete(sandbox_id=sandbox.id)
        deleted += 1
    if deleted:
        logger.info("Deleted %d sandbox pod(s) idle for more than %dh", deleted, max_idle_hours)


def _build_sandbox_backend(
    sandbox_config: SandboxBackendConfig,
    memory_routes: dict[str, BackendProtocol],
) -> tuple[BackendProtocol, Sequence[AsyncReleasableResource]]:
    """Build the Kubernetes sandbox backend."""
    _disable_buggy_kubernetes_upload()
    logger.info(
        "Building Kubernetes sandbox backend: namespace=%s, image=%s",
        sandbox_config.namespace,
        sandbox_config.image,
    )
    provider = KubernetesProvider(
        KubernetesProviderConfig(
            mode="raw",
            namespace=sandbox_config.namespace,
            image=sandbox_config.image,
            workdir=sandbox_config.workdir,
            cpu_request=sandbox_config.cpu_request,
            cpu_limit=sandbox_config.cpu_limit,
            memory_request=sandbox_config.memory_request,
            memory_limit=sandbox_config.memory_limit,
            startup_timeout_seconds=sandbox_config.startup_timeout_seconds,
            default_exec_timeout=sandbox_config.default_exec_timeout_seconds,
            # Records the pod's last execute() as an annotation, which the startup cleanup uses
            # to judge staleness; the provider itself does not enforce the TTL.
            ttl_idle_seconds=int(sandbox_config.pod_max_idle_hours * 3600),
        )
    )
    # Each start clears out sandbox pods left behind by earlier runs that crashed or were terminated.
    _delete_stale_sandbox_pods(provider, sandbox_config.pod_max_idle_hours)
    # The pod is labelled with a run-unique id, so if creation fails or is interrupted after the
    # pod exists, exactly the pod this run created can be found and deleted without touching
    # pods of other running agents.
    run_labels = {"run-id": uuid.uuid4().hex}
    try:
        kubernetes_sandbox = provider.get_or_create(labels=run_labels)
    except BaseException:
        _delete_sandbox_pods_matching(provider, run_labels)
        raise
    logger.info("Kubernetes sandbox ready: id=%s", kubernetes_sandbox.id)
    # The provider's sandbox is just a wrapper around its execution backend; reuse it to avoid
    # a second connection.
    sandbox = K8sSandbox(backend=kubernetes_sandbox._backend)  # pylint: disable=protected-access
    # Middleware offloads artifacts (conversation history, large tool results) under the
    # backend's artifacts_root, which the summarization middleware only reads from a
    # composite backend. The pod's root filesystem is not writable by the sandbox user, so
    # point the artifacts root at the pod's workdir instead of the default "/".
    composite = CompositeBackend(
        default=sandbox,
        routes=memory_routes,
        artifacts_root=sandbox_config.workdir,
    )
    logger.info("Artifacts root for middleware offloads: %s", composite.artifacts_root)
    return composite, (KubernetesSandboxReleasableResource(provider, kubernetes_sandbox.id),)


class KubernetesSandboxReleasableResource:  # pylint: disable=too-few-public-methods
    """Releases the Kubernetes sandbox pod when the agent shuts down."""

    def __init__(self, provider: KubernetesProvider, sandbox_id: str) -> None:
        self._provider = provider
        self._sandbox_id = sandbox_id

    async def close(self) -> None:
        """Delete the sandbox pod."""
        self._provider.delete(sandbox_id=self._sandbox_id)
        logger.info("Deleted Kubernetes sandbox %s", self._sandbox_id)
