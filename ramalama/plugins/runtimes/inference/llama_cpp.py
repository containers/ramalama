from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from http.client import HTTPConnection
from typing import Any, Literal, Optional, get_args
from urllib.parse import urlparse

from ramalama.benchmarks.manager import BenchmarksManager
from ramalama.benchmarks.schemas import BenchmarkRecord, get_benchmark_record
from ramalama.benchmarks.utilities import parse_json, print_bench_results
from ramalama.cli import (
    CoerceToBool,
    OverrideDefaultAction,
    _get_source_model,
    _rag_args,
    add_engine_args_argument,
    add_network_argument,
    default_image,
    default_rag_image,
    default_tools_image,
    get_shortnames,
    local_images,
    local_models,
    runtime_options,
    suppressCompleter,
)
from ramalama.common import (
    MNT_DIR,
    accel_image,
    engine_cmd,
    ensure_image,
    genname,
    get_gpu_type_env_vars,
    has_nvidia_vulkan_icd,
    is_windows_or_wsl,
    run_cmd,
    set_accel_env_vars,
    set_gpu_type_env_vars,
    version_tagged_image,
)
from ramalama.compose import Compose
from ramalama.config import ActiveConfig, DefaultConfig, coerce_to_bool
from ramalama.engine import Engine, dry_run, image_inspect
from ramalama.kube import Kube
from ramalama.logger import logger
from ramalama.model_store.constants import DIRECTORY_NAME_BLOBS, DIRECTORY_NAME_REFS, DIRECTORY_NAME_SNAPSHOTS
from ramalama.model_store.global_store import GlobalModelStore
from ramalama.model_store.reffile import RefJSONFile, migrate_reffile_to_refjsonfile
from ramalama.path_utils import file_uri_to_path, get_container_mount_path
from ramalama.plugins.loader import assemble_command
from ramalama.plugins.runtimes.inference.common import ContainerizedInferenceRuntimePlugin, enumerate_store_gguf_models
from ramalama.plugins.runtimes.inference.llama_cpp_commands import (
    LlamaCppCommands,
    _default_threads,
)
from ramalama.quadlet import Quadlet
from ramalama.quadlet import kube as quadlet_kube_unit
from ramalama.rag import RagTransport
from ramalama.tls import add_tls_args, tls_enabled, tls_mount_args
from ramalama.transports.api import APITransport
from ramalama.transports.base import compute_serving_port
from ramalama.transports.transport_factory import New, TransportFactory

GGUF_QUANTIZATION_MODES = Literal[
    "Q2_K",
    "Q3_K_S",
    "Q3_K_M",
    "Q3_K_L",
    "Q4_0",
    "Q4_K_S",
    "Q4_K_M",
    "Q5_0",
    "Q5_K_S",
    "Q5_K_M",
    "Q6_K",
    "Q8_0",
]
DEFAULT_GGUF_QUANTIZATION_MODE: GGUF_QUANTIZATION_MODES = "Q4_K_M"  # type: ignore[assignment]

# llama-server reads its API key from this variable when --api-key is not given.
LLAMA_API_KEY_ENV = "LLAMA_API_KEY"

# ramalama's own RAG container scripts read the same key from this variable:
# rag_framework guards its port with it and presents it to the llama-servers
# behind it, doc2rag only presents it.
RAG_API_KEY_ENV = "RAMALAMA_API_KEY"

# Name used for generated router-mode configuration when --name is not given.
ROUTER_NAME = "ramalama-router"


def api_key_headers(args: Any) -> dict[str, str]:
    """Authorization header for a keyed llama-server, empty when no key is set."""
    key = getattr(args, "server_api_key", None) or getattr(args, "api_key", None)
    return {"Authorization": f"Bearer {key}"} if key else {}


def _prepend_key_env(args: argparse.Namespace, entry: str) -> None:
    """Prepend an env entry to ``args.env``.

    Rebinds rather than mutating in place: _rag_args shallow-copies the model
    server's namespace to build the RAG proxy's, so the two share one list and
    appending to it would give each container the other's entries.
    """
    args.env = [entry, *(getattr(args, "env", None) or [])]


def router_mount_path(container_name: str) -> str:
    """Path a router-mode model is mounted at inside the container."""
    return f"{MNT_DIR}/{container_name}"


@dataclass
class LlamaCppConfig:
    backend: Literal["auto", "vulkan", "rocm", "cuda", "sycl", "openvino", "cann", "musa"] = "auto"
    cache_reuse: Optional[int] = None
    gguf_quantization_mode: GGUF_QUANTIZATION_MODES = DEFAULT_GGUF_QUANTIZATION_MODE  # type: ignore[assignment]
    ngl: Optional[str] = None
    ncmoe: Optional[int] = None
    server_api_key: Optional[str] = None
    spec_type: Optional[str] = None
    spec_draft_n_max: Optional[int] = None
    spec_draft_n_min: Optional[int] = None
    spec_draft_p_min: Optional[float] = None
    temp: float = 0.8
    thinking: Optional[bool] = None
    threads: int = field(default_factory=_default_threads)

    def __post_init__(self):
        if self.cache_reuse is not None:
            self.cache_reuse = int(self.cache_reuse)
        if self.ngl is not None:
            self.ngl = str(self.ngl)
        if self.ncmoe is not None:
            self.ncmoe = int(self.ncmoe)
        if self.server_api_key is not None:
            self.server_api_key = str(self.server_api_key)
        if self.spec_type is not None:
            self.spec_type = str(self.spec_type)
        if self.spec_draft_n_max is not None:
            self.spec_draft_n_max = int(self.spec_draft_n_max)
        if self.spec_draft_n_min is not None:
            self.spec_draft_n_min = int(self.spec_draft_n_min)
        if self.spec_draft_p_min is not None:
            self.spec_draft_p_min = float(self.spec_draft_p_min)
        self.temp = float(self.temp)
        self.threads = int(self.threads)
        if self.thinking is not None:
            self.thinking = coerce_to_bool(self.thinking)


def _positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue < 1:
        raise argparse.ArgumentTypeError(f"--models-max must be a positive integer, got {value}")
    return ivalue


class AddPathOrUrl(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if not isinstance(values, list):
            raise ValueError("AddPathOrUrl can only be used with the settings `nargs='+'`")
        setattr(namespace, self.dest, [])
        namespace.urls = []
        for value in values:
            parsed = urlparse(value)
            if parsed.scheme in ["http", "https"]:
                namespace.urls.append(value)
            else:
                getattr(namespace, self.dest).append(file_uri_to_path(value))


def get_gpu_backend_preferences(gpu_type: str) -> list[str]:
    """Returns preferred backends for a given GPU type in order of preference.
    Vulkan is a poor default on WSL2, so vendor backends are preferred there."""
    preferences = {
        "HIP_VISIBLE_DEVICES": ["vulkan", "rocm"],  # AMD: Vulkan preferred
        "CUDA_VISIBLE_DEVICES": ["cuda", "vulkan"],  # NVIDIA: CUDA preferred
        "INTEL_VISIBLE_DEVICES": ["vulkan", "sycl", "openvino"],  # Intel: Vulkan preferred
        "ASAHI_VISIBLE_DEVICES": ["vulkan"],  # Asahi: Vulkan only
        "ASCEND_VISIBLE_DEVICES": ["cann"],  # Ascend: CANN only
        "MUSA_VISIBLE_DEVICES": ["musa"],  # MUSA: MUSA only
        "GGML_VK_VISIBLE_DEVICES": ["vulkan"],  # Vulkan: Vulkan only
    }

    if is_windows_or_wsl():
        preferences["HIP_VISIBLE_DEVICES"] = ["rocm", "vulkan"]
        preferences["INTEL_VISIBLE_DEVICES"] = ["sycl", "vulkan", "openvino"]

    return preferences.get(gpu_type, [])


@lru_cache(maxsize=1)
def warn_without_nvidia_vulkan_icd() -> None:
    """Warn once when vulkan is picked for an NVIDIA GPU the host cannot drive.

    Vulkan is only usable on NVIDIA because the container toolkit injects the
    vendor ICD. Without it llama.cpp silently serves from the CPU, which is far
    slower but never fails, so say so up front."""
    if has_nvidia_vulkan_icd():
        return
    logger.warning(
        "No NVIDIA Vulkan ICD found in /usr/share/vulkan/icd.d or /etc/vulkan/icd.d. "
        "Inference may fall back to the CPU. Install the nvidia-container-toolkit, which "
        "provides the ICD for the container, or select the cuda backend with --backend cuda."
    )


def backend_to_gpu_env(backend: str) -> str:
    """Maps a backend name to its corresponding GPU environment variable."""
    mapping = {
        "vulkan": "GGML_VK_VISIBLE_DEVICES",
        "rocm": "HIP_VISIBLE_DEVICES",
        "cuda": "CUDA_VISIBLE_DEVICES",
        "sycl": "INTEL_VISIBLE_DEVICES",
        "openvino": "OPENVINO_VISIBLE_DEVICES",
        "cann": "ASCEND_VISIBLE_DEVICES",
        "musa": "MUSA_VISIBLE_DEVICES",
        "asahi": "ASAHI_VISIBLE_DEVICES",
    }
    return mapping.get(backend, "")


def get_available_backends() -> list[str]:
    """Returns available backends based on detected GPU, in preference order.
    Always includes 'auto' as the first option."""
    set_gpu_type_env_vars()
    gpu_type = next(iter(get_gpu_type_env_vars()), "")

    if gpu_type:
        preferences = get_gpu_backend_preferences(gpu_type)
        if preferences:
            return ["auto"] + preferences

    return ["auto", "vulkan"]


# GGML_VK_VISIBLE_DEVICES, the vulkan backend, is deliberately absent: it runs
# in the default image, and hardcoding the published tag here would ignore
# default_image / RAMALAMA_DEFAULT_IMAGE whenever a GPU is detected.
_LLAMA_CPP_IMAGES: dict[str, str] = {
    "ASAHI_VISIBLE_DEVICES": version_tagged_image("quay.io/ramalama/asahi"),
    "ASCEND_VISIBLE_DEVICES": version_tagged_image("quay.io/ramalama/cann"),
    "CUDA_VISIBLE_DEVICES": version_tagged_image("quay.io/ramalama/cuda"),
    "HIP_VISIBLE_DEVICES": version_tagged_image("quay.io/ramalama/rocm"),
    "INTEL_VISIBLE_DEVICES": version_tagged_image("quay.io/ramalama/intel-gpu"),
    "OPENVINO_VISIBLE_DEVICES": version_tagged_image("quay.io/ramalama/openvino"),
    "MUSA_VISIBLE_DEVICES": version_tagged_image("quay.io/ramalama/musa"),
}


def parse_models_payload(payload: Any) -> list[str]:
    """Parse model identifiers from a llama-server /models response body."""
    if not isinstance(payload, Mapping):
        raise ValueError("Invalid model list payload")

    if isinstance(payload.get("models"), list):
        models: list[str] = []
        for entry in payload["models"]:
            if not isinstance(entry, Mapping):
                continue
            if name := entry.get("name") or entry.get("model"):
                models.append(str(name))
        return models

    if isinstance(payload.get("data"), list):
        models = []
        for entry in payload["data"]:
            if isinstance(entry, Mapping) and (model_id := entry.get("id")):
                models.append(str(model_id))
        return models

    raise ValueError("Invalid model list payload")


# Upper bound (seconds) on each command made while probing for devices,
# so `ramalama info --devices` cannot hang on a stalled probe.
_DEVICE_PROBE_TIMEOUT = 60

# llama.cpp has no JSON output for its device listing, so we parse the lines
# printed by common_print_available_devices():
#   "  <name>: <description> (<total> MiB, <free> MiB free)"
# The description itself can contain parentheses (e.g. "Virtio-GPU Venus
# (Apple M4 Pro)"), so the memory group is anchored to the end of the line
# rather than matching the first "(".
_DEVICE_LINE_RE = re.compile(
    r"^\s*(?P<name>[^:]+):\s*(?P<description>.*?)\s*"
    r"\((?P<total>\d+)\s*MiB,\s*(?P<free>\d+)\s*MiB\s+free\)\s*$"
)


def _parse_list_devices(output: str) -> list[dict[str, Any]]:
    """Parse the output of `llama-server --list-devices` into structured entries."""
    devices: list[dict[str, Any]] = []
    collecting = False
    for line in output.splitlines():
        if line.startswith("Available devices:"):
            collecting = True
            continue
        if not collecting:
            continue
        match = _DEVICE_LINE_RE.match(line)
        if not match:
            continue
        devices.append(
            {
                "name": match.group("name").strip(),
                "description": match.group("description").strip(),
                "memory_total_mib": int(match.group("total")),
                "memory_free_mib": int(match.group("free")),
            }
        )
    return devices


class LlamaCppPlugin(LlamaCppCommands, ContainerizedInferenceRuntimePlugin):
    config_type = LlamaCppConfig

    @property
    def name(self) -> str:
        return "llama.cpp"

    def _convert_to_gguf(self, outdir, source_model, args):
        """Run llama-convert-hf-to-gguf inside a container to produce a GGUF file."""
        with tempfile.TemporaryDirectory(prefix="RamaLama_convert_src_") as srcdir:
            ref_file = source_model.model_store.get_ref_file(source_model.model_tag)
            for file in ref_file.files:
                blob_file_path = source_model.model_store.get_blob_file_path(file.hash)
                shutil.copyfile(blob_file_path, os.path.join(srcdir, file.name))
            engine = Engine(args)
            if engine.use_docker:
                # The uid in the container must match the euid on the host for contents of the
                # volumes to be readable.
                if hasattr(os, "geteuid"):
                    # Note: geteuid() doesn't exist on Windows, but this is only needed on Unix
                    engine.add_args(f"--user={os.geteuid()}")
            engine.add_volume(srcdir, "/model")
            engine.add_volume(outdir.name, "/output", opts="rw")
            args = copy.copy(args)
            args.model = source_model
            if not args.dryrun:
                config = ActiveConfig()
                should_pull = config.pull in ["always", "missing", "newer"]
                args.tools_image = ensure_image(
                    args.engine, args.tools_image, should_pull=should_pull, quiet=getattr(args, "quiet", False)
                )
            engine.add_container_image(args.tools_image, self._cmd_convert(args))
            if args.dryrun:
                engine.dryrun()
            else:
                engine.run()
        return self._quantize(source_model, args, outdir.name)

    def _quantize(self, source_model, args, model_dir):
        """Run llama-quantize inside a container to quantize a GGUF model."""
        engine = Engine(args)
        if engine.use_docker:
            # The uid in the container must match the euid on the host for contents of the
            # volumes to be readable.
            if hasattr(os, "geteuid"):
                # Note: geteuid() doesn't exist on Windows, but this is only needed on Unix
                engine.add_args(f"--user={os.geteuid()}")
        engine.add_volume(model_dir, "/model", opts="rw")
        if not args.dryrun:
            config = ActiveConfig()
            should_pull = config.pull in ["always", "missing", "newer"]
            args.image = ensure_image(
                args.engine, args.image, should_pull=should_pull, quiet=getattr(args, "quiet", False)
            )
        args = copy.copy(args)
        args.subcommand = "quantize"
        engine.add_container_image(args.image, self._cmd_quantize(args))
        if args.dryrun:
            engine.dryrun()
        else:
            engine.run()
        return f"{source_model.model_name}-{args.gguf}.gguf"

    def service_ready_check(self, conn: HTTPConnection, args: Any, model_name: Optional[str] = None) -> bool:
        container_name = f"container {args.name}" if getattr(args, 'container', None) else 'server'
        conn.request("GET", "/health")
        health_resp = conn.getresponse()
        health_resp.read()
        if health_resp.status not in (200, 404):
            logger.debug(f"{self.name} {container_name} /health {health_resp.status}: {health_resp.reason}")
            return False

        # /health is always public, but current llama.cpp gates /models behind the
        # API key, so a keyed server needs the header here or readiness never
        # succeeds. Older builds leave /models public; the header is harmless there.
        headers = api_key_headers(args)
        debuglevel = conn.debuglevel
        if headers:
            # http.client's raw debug output prints request headers to stdout
            # verbatim, and is_healthy turns it on for --debug, so this would echo
            # the key on every readiness poll. Mute it for the send; the response
            # trace carries no key.
            conn.set_debuglevel(0)
        try:
            conn.request("GET", "/models", headers=headers)
        finally:
            conn.set_debuglevel(debuglevel)
        models_resp = conn.getresponse()
        if models_resp.status != 200:
            logger.debug(f"{self.name} {container_name} /models status code {models_resp.status}: {models_resp.reason}")
            return False

        content = models_resp.read()
        if not content:
            logger.debug(f"{self.name} {container_name} /models returned an empty response")
            return False

        body = json.loads(content)
        try:
            model_names = parse_models_payload(body)
        except ValueError:
            logger.debug(f"{self.name} {container_name} /models does not include a model list in the response")
            return False
        if not model_name:
            if hasattr(args, 'MODEL') and isinstance(args.MODEL, str):
                model_name = New(args.MODEL, args).model_alias
            else:
                if not model_names:
                    logger.debug(f"{self.name} {container_name} /models returned no available models yet")
                    return False
                logger.debug(f"{self.name} {container_name} is ready (router mode)")
                return True

        if model_name not in model_names:
            logger.debug(
                f'{self.name} {container_name} /models does not include "{model_name}" in the model list: {model_names}'
            )
            return False

        logger.debug(f"{self.name} {container_name} is ready")
        return True

    def get_container_image(self, config: Any, detected_gpu_type: str) -> Optional[str]:
        rt_config = self.get_runtime_config(config)
        backend = rt_config.backend
        if backend == "auto":
            preferences = get_gpu_backend_preferences(detected_gpu_type)
            if preferences:
                gpu_type = backend_to_gpu_env(preferences[0])
                logger.debug(f"Auto mode selected {preferences[0]} backend for {detected_gpu_type}")
            else:
                gpu_type = detected_gpu_type
        else:
            gpu_type = backend_to_gpu_env(backend)
            if detected_gpu_type:
                preferences = get_gpu_backend_preferences(detected_gpu_type)
                if preferences and backend not in preferences:
                    gpu_name = detected_gpu_type.replace("_VISIBLE_DEVICES", "")
                    logger.warning(
                        f"Backend '{backend}' may not be compatible with detected {gpu_name} GPU. "
                        f"Recommended backends for {gpu_name}: {', '.join(preferences)}"
                    )

        if gpu_type == "GGML_VK_VISIBLE_DEVICES" and detected_gpu_type == "CUDA_VISIBLE_DEVICES":
            warn_without_nvidia_vulkan_icd()

        # In auto mode an image configured for the detected GPU is the user
        # pinning an image for their hardware, so it takes precedence over one
        # configured for the backend that was resolved from that hardware.
        override_keys = [detected_gpu_type, gpu_type] if backend == "auto" else [gpu_type]
        for key in override_keys:
            if key and (override := config.images.get(key)):
                return override

        return _LLAMA_CPP_IMAGES.get(gpu_type, config.default_image)

    def _container_image_is_ggml(self, args: argparse.Namespace) -> bool:
        if not args.container or args.dryrun:
            return False
        image = accel_image(ActiveConfig())
        default_image = accel_image(DefaultConfig())
        if image == default_image:
            return False
        try:
            # Bound the inspect: it runs before list_devices' own timed probe, so
            # without this a stalled engine would hang `ramalama info` here.
            image_entrypoint = image_inspect(
                args, image, format="{{ .Config.Entrypoint }}", timeout=_DEVICE_PROBE_TIMEOUT
            )
        except Exception as e:
            logger.debug(f"Error inspecting image {image}: {e}")
            return False  # Assume default image (non-ggml)
        # Upstream llama.cpp full image uses a wrapper script as the entrypoint
        return "tools.sh" in image_entrypoint

    def list_devices(self, args: argparse.Namespace) -> list[dict[str, Any]]:
        """Enumerate GPU/accelerator devices via llama.cpp's --list-devices.

        Uses the local ``llama-server`` when containers are disabled or no engine
        is available. Otherwise, runs inside the llama.cpp container image using
        its entrypoint: ``llama-server`` for ramalama images or ``--server`` for
        upstream wrapper images. A missing binary or image, probe error, or
        timeout yields an empty list.
        """
        cmd = ["llama-server", "--list-devices"]
        probe_name = None
        if args.container and getattr(args, "engine", None):
            # Use a throwaway copy for a no-pull, auto-removed run with the same
            # GPU passthrough as a real containerized run.
            probe_args = copy.copy(args)
            probe_args.dryrun = False
            probe_args.pull = "never"
            probe_args.subcommand = "info"
            probe_args.port = ""
            probe_args.detach = False
            # `info` does not register --keep-groups, so carry it from config;
            # otherwise the probe can miss group-gated devices.
            probe_args.podman_keep_groups = getattr(args, "podman_keep_groups", None) or ActiveConfig().keep_groups

            if self._container_image_is_ggml(probe_args):
                cmd = ["--server", "--list-devices"]

            # A timeout must remove the container: killing the engine client
            # does not stop the container it launched.
            probe_name = genname("ramalama-list-devices-")
            engine = Engine(probe_args)
            engine.add_name(probe_name)
            engine.add_container_image(accel_image(ActiveConfig()), cmd)
            cmd = engine.exec_args
        logger.debug("list_devices: %s", " ".join(cmd))

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=_DEVICE_PROBE_TIMEOUT)
        except subprocess.TimeoutExpired as e:
            logger.debug("list_devices probe timed out: %s", e)
            if probe_name is not None:
                self._remove_probe_container(args.engine, probe_name)
            return []
        except (subprocess.SubprocessError, OSError) as e:
            logger.debug("list_devices probe failed: %s", e)
            return []

        if result.returncode != 0:
            logger.debug("list_devices probe returned %d: %s", result.returncode, result.stderr.strip())
            return []

        return _parse_list_devices(result.stdout)

    @staticmethod
    def _remove_probe_container(engine: str, name: str) -> None:
        """Best-effort force-removal of a timed-out device-probe container.

        ``subprocess.run``'s timeout kills the engine client (SIGKILL on POSIX),
        which Podman does not proxy to the container, so ``--rm`` may never fire.
        Remove the named container explicitly, itself bounded so cleanup cannot
        hang either.
        """
        cleanup = [*engine_cmd(engine), "rm", "--force", name]
        try:
            subprocess.run(cleanup, capture_output=True, text=True, check=False, timeout=_DEVICE_PROBE_TIMEOUT)
        except (subprocess.SubprocessError, OSError) as e:
            logger.debug("list_devices cleanup of %s failed: %s", name, e)

    # --- subcommand registration ---

    def _add_backend_arg(self, parser: "argparse.ArgumentParser") -> None:
        rt_config = self.get_runtime_config(ActiveConfig())
        parser.add_argument(
            "--backend",
            dest="backend",
            default=rt_config.backend,
            choices=get_available_backends(),
            help="GPU backend to use (auto, vulkan, rocm, cuda, sycl, openvino, cann, musa). See man page for details.",
        )

    def _add_ngl_arg(self, parser: "argparse.ArgumentParser") -> None:
        parser.add_argument(
            "--ngl",
            dest="ngl",
            default=None,
            help="number of layers to store in VRAM: a number, 'auto', or 'all' (default: auto)",
            completer=suppressCompleter,
        )

    def _add_ncmoe_arg(self, parser: "argparse.ArgumentParser") -> None:
        parser.add_argument(
            "--ncmoe",
            dest="ncmoe",
            type=int,
            help="keep the Mixture of Experts (MoE) weights of the first N layers in the CPU",
            completer=suppressCompleter,
        )

    def _add_threads_arg(self, parser: "argparse.ArgumentParser") -> None:
        rt_config = self.get_runtime_config(ActiveConfig())
        parser.add_argument(
            "-t",
            "--threads",
            type=int,
            default=rt_config.threads,
            help=(
                f"number of cpu threads to use, the default is {rt_config.threads} on this system,"
                " -1 means use this default"
            ),
            completer=suppressCompleter,
        )

    def _add_api_key_arg(self, parser: "argparse.ArgumentParser", help_text: Optional[str] = None) -> None:
        """Register --api-key.

        Deliberately not in _add_inference_args: ramalama sandbox borrows that to
        build its own parsers and already owns a --api-key of its own, which it
        maps onto server_api_key at run time.
        """
        rt_config = self.get_runtime_config(ActiveConfig())
        parser.add_argument(
            "--api-key",
            dest="server_api_key",
            metavar="KEY",
            help=help_text or "require this API key on requests to the AI Model server (default: no authentication)",
            completer=suppressCompleter,
        )
        # Apply the configured default out of band: ArgumentParserWithDefaults
        # renders any default it is handed into the help text, and a key set in
        # ramalama.conf must not be printed by --help.
        parser.set_defaults(server_api_key=rt_config.server_api_key)

    def _add_inference_args(self, parser: "argparse.ArgumentParser", command: str, *, tls: bool = True) -> None:
        """Add llama.cpp-specific inference args to an already-created parser."""
        super()._add_inference_args(parser, command, tls=tls)
        rt_config = self.get_runtime_config(ActiveConfig())
        parser.add_argument(
            "--temp",
            dest="temp",
            type=float,
            default=rt_config.temp,
            help="temperature of the response from the AI model",
            completer=suppressCompleter,
        )
        self._add_backend_arg(parser)
        self._add_ngl_arg(parser)
        self._add_ncmoe_arg(parser)
        if command in ["run", "serve"]:
            parser.add_argument(
                "--cache-reuse",
                dest="cache_reuse",
                type=int,
                default=None,
                help="min chunk size to attempt reusing from the cache via KV shifting",
                completer=suppressCompleter,
            )
            parser.add_argument(
                "--logfile",
                dest="logfile",
                type=str,
                help="log output to a file",
                completer=suppressCompleter,
            )
            parser.add_argument(
                "--thinking",
                default=None,
                help="enable/disable thinking mode in reasoning models",
                action=CoerceToBool,
            )
            # TODO: vllm also supports draft/speculative models; refactor to common args
            parser.add_argument("--model-draft", help="Draft model", completer=local_models)
            parser.add_argument(
                "--spec-type",
                dest="spec_type",
                default=None,
                help="speculative decoding type(s), comma-separated (e.g. draft-mtp, draft-simple, ngram-simple)",
                completer=suppressCompleter,
            )
            parser.add_argument(
                "--spec-draft-n-max",
                dest="spec_draft_n_max",
                type=int,
                default=None,
                help="max number of tokens to draft for speculative decoding (default: 3)",
                completer=suppressCompleter,
            )
            parser.add_argument(
                "--spec-draft-n-min",
                dest="spec_draft_n_min",
                type=int,
                default=None,
                help="min number of draft tokens for speculative decoding (default: 0)",
                completer=suppressCompleter,
            )
            parser.add_argument(
                "--spec-draft-p-min",
                dest="spec_draft_p_min",
                type=float,
                default=None,
                help="min speculative decoding probability (default: 0.0)",
                completer=suppressCompleter,
            )
        self._add_threads_arg(parser)
        if command == "serve":
            if tls:
                # llama-server terminates TLS itself
                add_tls_args(parser)
            parser.add_argument(
                "--webui",
                dest="webui",
                choices=["on", "off"],
                default="on",
                help="enable or disable the web UI (default: on)",
            )

    @staticmethod
    def _set_openvino_env(args: argparse.Namespace) -> None:
        """Set OpenVINO env vars when Intel GPU is detected and openvino backend is selected (llama.cpp-specific)."""
        if not os.environ.get("INTEL_VISIBLE_DEVICES"):
            return
        if getattr(args, "backend", None) != "openvino":
            return

        openvino_env = [
            f"GGML_OPENVINO_DEVICE={os.environ.get('GGML_OPENVINO_DEVICE', 'GPU')}",
            f"GGML_OPENVINO_STATEFUL_EXECUTION={os.environ.get('GGML_OPENVINO_STATEFUL_EXECUTION', 1)}",
        ]
        args.env = openvino_env + getattr(args, "env", [])

    def post_process_args(self, args: argparse.Namespace) -> None:
        super().post_process_args(args)
        if tls_enabled(args) and getattr(args, "rag", None):
            # The RAG framework proxies the model server over plain HTTP, so
            # only its own listener could be wrapped in TLS, not the model's.
            raise ValueError("ramalama serve --rag does not support serving over TLS.")
        if not getattr(args, "server_api_key", None):
            return
        # llama-stack fronts llama-server on the only published port, and neither
        # requires a key of its clients nor presents one upstream, so the port the
        # user reaches would be unauthenticated. --rag is supported: every port it
        # publishes is keyed, see _set_rag_api_key_env.
        if getattr(args, "api", None) == "llama-stack":
            raise ValueError("--api-key is not supported with --api llama-stack: llama-stack cannot present a key.")

    @staticmethod
    def _set_server_api_key_env(args: argparse.Namespace) -> None:
        """Hand the server API key to llama-server through LLAMA_API_KEY.

        The key travels in the environment rather than in argv, so it appears in
        neither llama-server's nor the container engine's command line. A key
        given as --api-key is still in ramalama's own argv; one read from
        ramalama.conf is in no process table at all. llama.cpp applies env values
        before parsing the command line, so this is equivalent to passing
        --api-key.
        """
        key = getattr(args, "server_api_key", None)
        if not key:
            return

        os.environ[LLAMA_API_KEY_ENV] = key
        if getattr(args, "generate", None):
            # Generated quadlet/kube/compose files are read without ramalama in the
            # picture, so they need the literal value. It lands there in plaintext.
            _prepend_key_env(args, f"{LLAMA_API_KEY_ENV}={key}")
        elif getattr(args, "container", False):
            # Bare name: podman/docker inherit the value from our own environment,
            # keeping it off the engine command line.
            _prepend_key_env(args, LLAMA_API_KEY_ENV)

    def handle_subcommand(self, command: str, args: argparse.Namespace) -> list[str]:
        set_accel_env_vars()
        self._set_openvino_env(args)
        self._set_server_api_key_env(args)
        return super().handle_subcommand(command, args)

    def _do_run(self, args: argparse.Namespace, model: Any) -> None:
        # run chats against the server it just started, so the client has to present
        # the key the server now demands. chat.add_api_key() reads args.api_key. Set
        # it before the RAG branch, whose namespace is copied from this one.
        if getattr(args, "server_api_key", None):
            args.api_key = args.server_api_key
        if getattr(args, "rag", None):
            if isinstance(model, APITransport):
                raise ValueError("ramalama run --rag is not supported for hosted API transports.")
            self._run_rag(args, model)
            return
        super()._do_run(args, model)

    def _do_serve(self, args: argparse.Namespace, model: Any) -> None:
        if getattr(args, "rag", None):
            self._serve_rag(args, model)
            return
        super()._do_serve(args, model)

    def _serve_handler(self, args: argparse.Namespace) -> None:
        if not args.container:
            args.detach = False

        if len(args.MODEL) != 1:
            return self._serve_router(args)

        args.MODEL = args.MODEL[0]
        if isinstance(getattr(args, "model", None), list):
            args.model = args.MODEL

        super()._serve_handler(args)

    def _prepare_router(self, args: argparse.Namespace) -> tuple[list[tuple[str, str]], list[str]]:
        """Resolve the models to serve and build the llama-server command for router mode."""
        if not args.container:
            sys.exit("Error: multi-model router mode requires a container runtime.")

        set_accel_env_vars()
        args.router_mode = True

        if args.MODEL:
            models = self._resolve_specified_models(args)
        else:
            store = GlobalModelStore(args.store)
            self._migrate_store_ref_files(store)
            models = enumerate_store_gguf_models(
                store,
                DIRECTORY_NAME_REFS,
                DIRECTORY_NAME_BLOBS,
                RefJSONFile,
            )

        if not models:
            sys.exit("Error: no GGUF models found in the model store. Pull a model first with: ramalama pull <model>")

        if not args.dryrun and not getattr(args, "image", None):
            config = ActiveConfig()
            should_pull = False if getattr(args, "generate", None) else config.pull in ["always", "missing", "newer"]
            args.image = ensure_image(config.engine, accel_image(config), should_pull=should_pull)

        return models, self.handle_subcommand("serve", args)

    def _build_router_engine(self, args: argparse.Namespace) -> Engine:
        """Resolve models and build an Engine with bind mounts for router mode."""
        models, cmd = self._prepare_router(args)

        engine = Engine(args)
        name = getattr(args, "name", None) or genname()
        args.name = name
        engine.add(["--label", "ai.ramalama", "--name", name, "--env=HOME=/tmp", "--init"])

        for host_path, container_name in models:
            container_host_path = get_container_mount_path(host_path)
            engine.add(
                [
                    f"--mount=type=bind,src={container_host_path},"
                    f"destination={router_mount_path(container_name)},ro{engine.relabel()}"
                ]
            )

        for mount in tls_mount_args(engine, args):
            engine.add([mount])

        engine.add([args.image] + cmd)
        return engine

    @staticmethod
    def _generate_router_config(args: argparse.Namespace, models: list[tuple[str, str]], cmd: list[str]) -> None:
        """Write the quadlet/kube/compose files for a router-mode server."""
        # Router mode has no single model to name the output after, so fall back
        # to a fixed name when --name was not given.
        name = getattr(args, "name", None) or ROUTER_NAME
        args.name = name
        # The models are plain bind mounts of store blobs, so they map onto the
        # multi-part model support the generators already have.
        model_parts = [(host_path, router_mount_path(container_name)) for host_path, container_name in models]
        gen_type = args.generate.gen_type

        files: list[Any] = []
        if gen_type == "quadlet":
            files = Quadlet(name, ("", ""), None, None, args, cmd, False, model_parts, None).generate()
        elif gen_type in ("kube", "quadlet/kube"):
            kube = Kube(name, ("", ""), None, None, args, cmd, None, False, model_parts=model_parts)
            files = [kube.generate()]
            if gen_type == "quadlet/kube":
                files.append(quadlet_kube_unit(name, f"RamaLama {name} Kubernetes YAML - AI Model Service"))
        elif gen_type == "compose":
            files = [Compose(name, ("", ""), None, None, args, cmd, None, model_parts=model_parts).generate()]

        for generated_file in files:
            generated_file.write(args.generate.output_dir)

    def _serve_router(self, args: argparse.Namespace) -> None:
        """Serve multiple models using llama.cpp router mode (container-only)."""
        args.port = compute_serving_port(args)

        if getattr(args, "generate", None):
            models, cmd = self._prepare_router(args)
            self._generate_router_config(args, models, cmd)
            return

        engine = self._build_router_engine(args)

        if args.dryrun:
            engine.dryrun()
            return
        engine.exec()

    def serve_router_nonblocking(self, args: argparse.Namespace) -> None:
        """Start the router-mode server non-blocking (for sandbox use)."""
        args.detach = True
        engine = self._build_router_engine(args)

        if args.dryrun:
            engine.dryrun()
            return

        subprocess.Popen(engine.exec_args)

    @staticmethod
    def _migrate_store_ref_files(store: Any) -> None:
        """Migrate any old-format ref files to JSON before enumeration."""
        for root, subdirs, _ in os.walk(store.path):
            if DIRECTORY_NAME_REFS not in subdirs:
                continue
            ref_dir = os.path.join(root, DIRECTORY_NAME_REFS)
            for ref_file_name in os.listdir(ref_dir):
                ref_file_path = os.path.join(ref_dir, ref_file_name)
                migrate_reffile_to_refjsonfile(ref_file_path, os.path.join(root, DIRECTORY_NAME_SNAPSHOTS))

    @staticmethod
    def _resolve_specified_models(args: argparse.Namespace) -> list[tuple[str, str]]:
        """Resolve user-specified model names to (host_blob_path, container_name.gguf) tuples."""
        models: list[tuple[str, str]] = []
        seen_names: set[str] = set()
        for model_name in args.MODEL:
            model = New(model_name, args)
            model.ensure_model_exists(args)
            host_path = model._get_entry_model_path(False, False, False)
            alias = model.model_alias.replace("/", "-")
            name = f"{alias}.gguf"
            if name in seen_names:
                i = 2
                candidate = f"{alias}-{i}.gguf"
                while candidate in seen_names:
                    i += 1
                    candidate = f"{alias}-{i}.gguf"
                name = candidate
            seen_names.add(name)
            models.append((host_path, name))
        return models

    def _add_rag_args(self, parser: "argparse.ArgumentParser") -> None:
        parser.add_argument(
            "--rag", help="RAG vector database or OCI Image to be served with the model", completer=local_models
        )
        parser.add_argument(
            "--rag-image",
            default=default_rag_image(),
            help="OCI container image to run with the specified RAG data",
            action=OverrideDefaultAction,
            completer=local_images,
        )

    def _run_rag(self, args: argparse.Namespace, model: Any) -> None:
        if not args.container:
            raise ValueError("ramalama run --rag cannot be run with the --nocontainer option.")
        args = _rag_args(args)
        model = RagTransport(model, assemble_command(args.model_args), args)
        model.ensure_model_exists(args)
        self._serve_rag_pipeline(args, lambda: model.run(args, assemble_command(args)))

    def _serve_rag(self, args: argparse.Namespace, model: Any) -> None:
        if not args.container:
            raise ValueError("ramalama serve --rag cannot be run with the --nocontainer option.")
        args = _rag_args(args)
        model = RagTransport(model, assemble_command(args.model_args), args)
        model.ensure_model_exists(args)
        self._serve_rag_pipeline(args, lambda: model.serve(args, assemble_command(args)))

    def _serve_rag_pipeline(self, args: argparse.Namespace, dispatch: Callable[[], None]) -> None:
        """Start the RAG helper servers on a private network, then run ``dispatch``.

        The model server, embedding server, and RAG proxy all join a shared
        private network so they reach each other by container name. Each of the
        three also publishes a port of its own, so a key has to cover all of
        them, not just the proxy the user talks to.

        ``dispatch`` blocks for as long as the proxy runs, except under
        --detach, where it returns as soon as the proxy is backgrounded. A
        backgrounded proxy is useless without the helpers it talks to and the
        network it reaches them on, so those are reported rather than torn
        down; the user stops them with the printed command.
        """
        from ramalama.engine import remove_network
        from ramalama.plugins.runtimes.inference.rag.handler import (
            _cleanup_servers,
            _report_skipped_cleanup,
            _setup_rag_network,
        )

        self._set_rag_api_key_env(args)
        network_created = _setup_rag_network(args)
        # Name the proxy up front so the cleanup report can refer to it; the
        # engine would otherwise generate a name it keeps to itself.
        args.name = getattr(args, "name", None) or genname()
        embed_serve_args = None
        embed_proc = None
        backgrounded = False
        try:
            embed_serve_args, embed_proc = self._start_rag_embedding_server(args)
            dispatch()
            # Only once dispatch has returned without raising is there anything
            # running worth keeping; a failed start leaves nothing to detach to.
            backgrounded = bool(getattr(args, "detach", False))
        finally:
            if backgrounded:
                _report_skipped_cleanup(args, [args, args.model_args, embed_serve_args], network_created, "--detach")
            else:
                if embed_serve_args is not None:
                    _cleanup_servers(args, [embed_serve_args], [embed_proc])
                if network_created:
                    remove_network(args, args.network)

    @staticmethod
    def _set_rag_api_key_env(args: argparse.Namespace) -> None:
        """Hand the server API key to a RAG container through RAMALAMA_API_KEY.

        ``args`` is the RAG container's own namespace, either the serve proxy's
        or doc2rag's; the llama.cpp servers it talks to pick the key up from
        LLAMA_API_KEY instead. The serve proxy also inherits that name, because
        its namespace is a shallow copy of the model server's, which is harmless
        since it reads RAMALAMA_API_KEY. As with the model server the name is
        passed bare, so the engine inherits the value from our environment
        instead of putting it on its command line.
        """
        key = getattr(args, "server_api_key", None)
        if not key:
            return

        os.environ[RAG_API_KEY_ENV] = key
        _prepend_key_env(args, RAG_API_KEY_ENV)

    def _start_rag_embedding_server(self, args):
        """Start a llama.cpp embedding server for RAG inference and set embed_url on args."""
        from ramalama.plugins.runtimes.inference.rag.handler import (
            EMBEDDING_MODEL,
            _build_serve_args,
            _cleanup_servers,
            _wait_for_server,
        )

        embedding_model = EMBEDDING_MODEL
        set_accel_env_vars()

        embed_port = compute_serving_port(args, quiet=True, exclude=[args.port, args.model_args.port])
        embed_serve_args = _build_serve_args(args.model_args, embedding_model, embed_port, runtime_args=["--embedding"])
        # Internal models should always be pullable regardless of the user's --pull flag
        embed_serve_args.pull = ActiveConfig().pull

        embed_transport = New(embedding_model, embed_serve_args)
        if isinstance(embed_transport, APITransport):
            raise ValueError(
                f"embedding model {embedding_model} resolved to an API transport, which cannot serve locally"
            )
        embed_transport.ensure_model_exists(embed_serve_args)

        embed_cmd = assemble_command(embed_serve_args)
        embed_proc = embed_transport.serve_nonblocking(embed_serve_args, embed_cmd)

        if not args.dryrun:
            # The container is up from here on, but the caller only learns its
            # name from the return value below. Raising past that point would
            # strand it: _serve_rag_pipeline has nothing to pass to
            # _cleanup_servers, and remove_network only gets away with tidying
            # it up on podman, where `network rm -f` takes attached containers
            # with it. Docker's has no such flag and refuses outright.
            try:
                _wait_for_server(self, embed_serve_args, embed_transport.model_alias)
            except BaseException:
                _cleanup_servers(args, [embed_serve_args], [embed_proc])
                raise

        # Reach the embedding server by its container name over the shared private
        # network (serve_nonblocking assigned the name above).
        args.embed_url = f"http://{embed_serve_args.name}:{embed_port}"
        return embed_serve_args, embed_proc

    def _register_run_subcommand(self, subparsers: "argparse._SubParsersAction") -> "argparse.ArgumentParser":
        parser = super()._register_run_subcommand(subparsers)
        self._add_rag_args(parser)
        self._add_api_key_arg(parser)
        return parser

    def _add_model_argument(self, parser: "argparse.ArgumentParser") -> None:
        parser.add_argument("MODEL", nargs="*", default=[], completer=local_models)

    def _register_serve_subcommand(self, subparsers: "argparse._SubParsersAction") -> "argparse.ArgumentParser":
        parser = super()._register_serve_subcommand(subparsers)
        self._add_rag_args(parser)
        self._add_api_key_arg(parser)
        parser.add_argument(
            "--models-max",
            dest="models_max",
            type=_positive_int,
            default=4,
            help="maximum number of models to load concurrently in router mode (default: 4)",
            completer=suppressCompleter,
        )
        return parser

    def register_subcommands(self, subparsers: "argparse._SubParsersAction") -> None:
        super().register_subcommands(subparsers)

        # bench / benchmark
        bench_parser = subparsers.add_parser("bench", aliases=["benchmark"], help="benchmark specified AI Model")
        runtime_options(bench_parser, "bench")
        self._add_backend_arg(bench_parser)
        self._add_ngl_arg(bench_parser)
        self._add_ncmoe_arg(bench_parser)
        self._add_threads_arg(bench_parser)
        bench_parser.add_argument(
            "--runtime-args",
            dest="runtime_args",
            default="",
            type=str,
            help="arguments to add to runtime invocation",
            completer=suppressCompleter,
        )
        bench_parser.add_argument("MODEL", completer=local_models)
        bench_parser.add_argument(
            "--format",
            choices=["table", "json"],
            default="table",
            help="output format (table or json)",
        )
        bench_parser.set_defaults(func=self._bench_handler)

        # perplexity
        perplexity_parser = subparsers.add_parser("perplexity", help="calculate perplexity for specified AI Model")
        runtime_options(perplexity_parser, "perplexity")
        self._add_inference_args(perplexity_parser, "perplexity")
        perplexity_parser.add_argument("--file", type=str, default=None, help="file containing the sample prompt")
        perplexity_parser.add_argument("MODEL", completer=local_models)
        perplexity_parser.set_defaults(func=self._perplexity_handler)

        # convert
        config = ActiveConfig()
        rt_config = self.get_runtime_config(config)
        convert_parser = subparsers.add_parser(
            "convert",
            help="convert AI Model from local storage to OCI Image",
            formatter_class=argparse.RawTextHelpFormatter,
        )
        convert_parser.add_argument("--carimage", default=config.carimage, help=argparse.SUPPRESS)
        convert_parser.add_argument(
            "--gguf",
            choices=get_args(GGUF_QUANTIZATION_MODES),
            nargs="?",
            const=rt_config.gguf_quantization_mode,
            default=None,
            help=f"GGUF quantization format. If specified without value, {rt_config.gguf_quantization_mode} is used.",
        )
        add_network_argument(convert_parser)
        convert_parser.add_argument(
            "--tools-image",
            default=default_tools_image(),
            help="Image to use for conversion to GGUF",
            action=OverrideDefaultAction,
            completer=local_images,
        )
        convert_parser.add_argument(
            "--image",
            default=default_image(),
            help="Image to use for quantization",
            action=OverrideDefaultAction,
            completer=local_images,
        )
        convert_parser.add_argument(
            "--pull",
            dest="pull",
            type=str,
            default=config.pull,
            choices=["always", "missing", "never", "newer"],
            help="pull image policy",
        )
        add_engine_args_argument(convert_parser)
        convert_parser.add_argument(
            "--type",
            default=config.convert_type,
            choices=["artifact", "car", "raw"],
            help="""\
type of OCI Model Image to push.

Model "artifact" stores the AI Model as an OCI Artifact.
Model "car" includes base image with the model stored in a /models subdir.
Model "raw" contains the model and a link file model.file to it stored at /.""",
        )
        convert_parser.add_argument("SOURCE")
        convert_parser.add_argument("TARGET")
        convert_parser.set_defaults(func=self._convert_handler)

        # benchmarks (manage stored results)
        config = ActiveConfig()
        storage_folder = config.benchmarks.storage_folder
        epilog = f"Storage folder: {storage_folder}" if storage_folder else "Storage folder: not configured"
        benchmarks_parser = subparsers.add_parser(
            "benchmarks",
            help="manage and view benchmark results",
            epilog=epilog,
        )
        benchmarks_parser.set_defaults(func=lambda _: benchmarks_parser.print_help())
        benchmarks_subparsers = benchmarks_parser.add_subparsers(dest="benchmarks_command", metavar="[command]")
        benchmarks_list_parser = benchmarks_subparsers.add_parser("list", help="list benchmark results")
        benchmarks_list_parser.add_argument(
            "--limit", type=int, default=None, help="limit number of results to display"
        )
        benchmarks_list_parser.add_argument("--offset", type=int, default=0, help="offset for pagination")
        benchmarks_list_parser.add_argument(
            "--format", choices=["table", "json"], default="table", help="output format (table or json)"
        )
        benchmarks_list_parser.set_defaults(func=self._benchmarks_list_handler)

        # rag
        name_map = getattr(subparsers, "_name_parser_map", {})
        if "rag" not in name_map and ActiveConfig().container:
            self._register_rag_subcommand(subparsers)

    def _register_rag_subcommand(self, subparsers: "argparse._SubParsersAction") -> None:
        from ramalama.plugins.runtimes.inference.rag.cli import register_rag_subcommand

        register_rag_subcommand(self, subparsers)

    def _convert_handler(self, args: argparse.Namespace) -> None:
        if not args.container:
            raise ValueError("convert command cannot be run with the --nocontainer option.")

        shortnames = get_shortnames()
        tgt = shortnames.resolve(args.TARGET)
        model = TransportFactory(tgt, args, transport="oci").create_oci()
        source_model = _get_source_model(args)
        model.convert(source_model, args)

    def _bench_handler(self, args: argparse.Namespace) -> None:
        model = New(args.MODEL, args)
        model.ensure_model_exists(args)

        if isinstance(model, APITransport):
            raise NotImplementedError("bench is not supported for hosted API transports.")

        cmd = assemble_command(args)
        set_accel_env_vars()
        output_format = getattr(args, "format", "table")

        if args.dryrun:
            if args.container:
                model.setup_container(args)
                model.setup_mounts(args)
                model.engine.add_container_image(args.image, cmd)
                model.engine.dryrun()
            else:
                dry_run(cmd)
            return

        if args.container:
            # Re-derive the image from the (now backend-synced) config, like run/serve.
            # The eager --image default is computed before --backend is applied.
            config = ActiveConfig()
            should_pull = config.pull in ["always", "missing", "newer"]
            args.image = ensure_image(
                config.engine, accel_image(config), should_pull=should_pull, quiet=getattr(args, "quiet", False)
            )
            model.setup_container(args)
            model.setup_mounts(args)
            model.engine.add_container_image(args.image, cmd)
            result = model.engine.run_process()
        else:
            result = run_cmd(cmd, encoding="utf-8")

        try:
            bench_results = parse_json(result.stdout)
        except (json.JSONDecodeError, ValueError):
            raise ValueError(f"Could not parse benchmark output. Expected JSON but got:\n{result.stdout}")

        base_payload: dict = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "configuration": {
                "container_image": args.image,
                "container_runtime": args.engine,
                "inference_engine": args.runtime,
                "runtime_args": cmd,
            },
        }
        results: list[BenchmarkRecord] = [
            get_benchmark_record({"result": r, **base_payload}, "v1") for r in bench_results
        ]

        if output_format == "json":
            print(result.stdout)
        else:
            print_bench_results(results)

        config = ActiveConfig()
        if not config.benchmarks.disable:
            BenchmarksManager(config.benchmarks.storage_folder).save(results)

    def _perplexity_handler(self, args: argparse.Namespace) -> None:
        model = New(args.MODEL, args)
        model.ensure_model_exists(args)

        if isinstance(model, APITransport):
            raise NotImplementedError("perplexity is not supported for hosted API transports.")

        set_accel_env_vars()
        if args.file is not None and args.container:
            args.engine_args.append(
                f"--mount=type=bind,src={get_container_mount_path(args.file)},destination=/data/samples.txt,ro"
            )
        model.execute_command(assemble_command(args), args)

    def _benchmarks_list_handler(self, args: argparse.Namespace) -> None:
        config = ActiveConfig()
        bench_manager = BenchmarksManager(config.benchmarks.storage_folder)
        results = bench_manager.list()

        if not results:
            print("No benchmark results found")
            return

        if args.format == "json":
            output = [asdict(item) for item in results]
            print(json.dumps(output, indent=2, sort_keys=True))
        else:
            print_bench_results(results)
