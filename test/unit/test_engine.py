import ssl
import unittest
from argparse import Namespace
from http.client import HTTPException
from json import JSONDecodeError
from subprocess import CalledProcessError, TimeoutExpired
from unittest.mock import Mock, call, patch

import pytest

import ramalama.engine


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.base_args = Namespace(
            engine="podman",
            debug=False,
            dryrun=False,
            pull="never",
            image="test-image:latest",
            quiet=True,
            selinux=False,
        )

    def test_init_basic(self):
        engine = ramalama.engine.Engine(self.base_args)
        self.assertEqual(engine.use_podman, True)
        self.assertEqual(engine.use_docker, False)

    def _cuda_device_args(self, engine_name, visible_devices, selected=()):
        args = Namespace(**{**vars(self.base_args), "engine": engine_name})
        engine = ramalama.engine.Engine(args)
        engine.exec_args = []
        with (
            patch("ramalama.engine.get_accel_env_vars", return_value={"CUDA_VISIBLE_DEVICES": visible_devices}),
            patch("glob.glob", return_value=[]),
            patch.object(ramalama.common, "podman_machine_accel", False),
            patch.object(ramalama.common, "nvidia_selected_devices", list(selected)),
        ):
            engine.add_device_options()
        return engine.exec_args

    def test_cuda_device_options_podman(self):
        exec_args = self._cuda_device_args("podman", "0,1")
        self.assertEqual(exec_args, ["--device", "nvidia.com/gpu=all", "-e", "CUDA_VISIBLE_DEVICES=0,1"])

    def test_cuda_device_options_docker(self):
        exec_args = self._cuda_device_args("docker", "0,1")
        self.assertEqual(exec_args, ["--gpus", "all", "-e", "CUDA_VISIBLE_DEVICES=0,1"])

    def test_cuda_device_options_podman_selection(self):
        # Only the selected GPU is passed in, so it is device 0 in the container
        # and every backend sees just that one, Vulkan included.
        exec_args = self._cuda_device_args("podman", "1", selected=["1"])
        self.assertEqual(exec_args, ["--device", "nvidia.com/gpu=1", "-e", "CUDA_VISIBLE_DEVICES=0"])

    def test_cuda_device_options_docker_selection(self):
        exec_args = self._cuda_device_args("docker", "1,2", selected=["1", "2"])
        self.assertEqual(exec_args, ["--gpus", '"device=1,2"', "-e", "CUDA_VISIBLE_DEVICES=0,1"])

    def _host_gpu_device_args(self, accel_env_vars):
        engine = ramalama.engine.Engine(self.base_args)
        engine.exec_args = []
        host_devices = ["/dev/accel", "/dev/dri", "/dev/kfd"]
        with (
            patch("ramalama.engine.get_accel_env_vars", return_value=dict(accel_env_vars)),
            # A GPU that WSL would expose as /dev/dxg is a native one here.
            patch("ramalama.engine.is_windows_or_wsl", return_value=False),
            patch("os.path.exists", lambda path: path in host_devices),
            patch("glob.glob", lambda path: [path] if path in host_devices else []),
            patch.object(ramalama.common, "podman_machine_accel", False),
            patch.object(ramalama.common, "nvidia_selected_devices", []),
        ):
            engine.add_device_options()
        return engine.exec_args

    def test_host_gpu_devices(self):
        exec_args = self._host_gpu_device_args({"HIP_VISIBLE_DEVICES": "0"})
        self.assertEqual(
            exec_args,
            [
                "--device",
                "/dev/accel",
                "--device",
                "/dev/dri",
                "--device",
                "/dev/kfd",
                "-e",
                "HIP_VISIBLE_DEVICES=0",
            ],
        )

    def test_host_gpu_devices_left_out_for_nvidia(self):
        # The container toolkit passes the NVIDIA GPUs in itself, so /dev/dri
        # could only add a GPU that was not asked for - an iGPU on a hybrid
        # host - and the Vulkan backend would offload onto it.
        exec_args = self._host_gpu_device_args({"CUDA_VISIBLE_DEVICES": "0"})
        self.assertEqual(exec_args, ["--device", "nvidia.com/gpu=all", "-e", "CUDA_VISIBLE_DEVICES=0"])

    def _wsl_device_args(self, accel_env_var, windows_or_wsl):
        engine = ramalama.engine.Engine(self.base_args)
        engine.exec_args = []
        with (
            patch("ramalama.engine.get_accel_env_vars", return_value={accel_env_var: "0"}),
            patch("ramalama.engine.is_windows_or_wsl", return_value=windows_or_wsl),
            patch("glob.glob", return_value=[]),
            patch.object(ramalama.common, "podman_machine_accel", False),
        ):
            engine.add_device_options()
        return engine.exec_args

    def test_intel_device_options_native(self):
        exec_args = self._wsl_device_args("INTEL_VISIBLE_DEVICES", False)
        self.assertEqual(exec_args, ["-e", "INTEL_VISIBLE_DEVICES=0"])

    def test_wsl_device_options(self):
        # WSL exposes the AMD GPU the same way as the Intel one. Also covers
        # ramalama running inside a WSL distro, where platform.system() reports
        # "Linux" but the GPU is still /dev/dxg.
        for accel_env_var in ("HIP_VISIBLE_DEVICES", "INTEL_VISIBLE_DEVICES"):
            with self.subTest(accel_env_var=accel_env_var):
                exec_args = self._wsl_device_args(accel_env_var, True)
                self.assertEqual(
                    exec_args,
                    [
                        "--device",
                        "/dev/dxg",
                        "--mount",
                        "type=bind,src=/usr/lib/wsl,dst=/usr/lib/wsl",
                        "-e",
                        f"{accel_env_var}=0",
                    ],
                )

    def test_add_container_labels(self):
        args = Namespace(**vars(self.base_args), MODEL="test-model", port="8080", subcommand="run")
        engine = ramalama.engine.Engine(args)
        exec_args = engine.exec_args
        self.assertNotIn("--rm", exec_args)
        self.assertIn("--label", exec_args)
        self.assertIn("ai.ramalama.model=test-model", exec_args)
        self.assertIn("ai.ramalama.port=8080", exec_args)
        self.assertIn("ai.ramalama.command=run", exec_args)

    def test_serve_rm(self):
        args = Namespace(**vars(self.base_args), MODEL="test-model", port="8080", subcommand="serve")
        engine = ramalama.engine.Engine(args)
        exec_args = engine.exec_args
        self.assertIn("--rm", exec_args)

    @patch('os.access')
    @patch('ramalama.engine.check_nvidia')
    def test_add_oci_runtime_nvidia(self, mock_check_nvidia, mock_os_access):
        mock_check_nvidia.return_value = "cuda"
        mock_os_access.return_value = True

        # Test Podman
        podman_engine = ramalama.engine.Engine(self.base_args)
        self.assertIn("--runtime", podman_engine.exec_args)
        self.assertIn("/usr/bin/nvidia-container-runtime", podman_engine.exec_args)

        # Test Podman when nvidia-container-runtime executable is missing
        # This is expected with the official package
        mock_os_access.return_value = False
        podman_engine = ramalama.engine.Engine(self.base_args)
        self.assertNotIn("--runtime", podman_engine.exec_args)
        self.assertNotIn("/usr/bin/nvidia-container-runtime", podman_engine.exec_args)

        # Test Docker
        args = self.base_args
        args.engine = "docker"
        docker_args = Namespace(**vars(args))
        docker_engine = ramalama.engine.Engine(docker_args)
        self.assertIn("--runtime", docker_engine.exec_args)
        self.assertIn("nvidia", docker_engine.exec_args)

    def test_add_privileged_options(self):
        # Test non-privileged (default)
        engine = ramalama.engine.Engine(self.base_args)
        self.assertIn("--security-opt=label=disable", engine.exec_args)
        self.assertIn("--cap-drop=all", engine.exec_args)

        # Test privileged
        privileged_args = Namespace(**vars(self.base_args), privileged=True)
        privileged_engine = ramalama.engine.Engine(privileged_args)
        self.assertIn("--privileged", privileged_engine.exec_args)

    def test_add_selinux(self):
        self.base_args.selinux = True
        # Test non-privileged (default)
        engine = ramalama.engine.Engine(self.base_args)
        self.assertNotIn("--security-opt=label=disable", engine.exec_args)

    def test_add_port_option(self):
        args = Namespace(**vars(self.base_args), port="8080")
        engine = ramalama.engine.Engine(args)
        self.assertIn("-p", engine.exec_args)
        self.assertIn("8080:8080", engine.exec_args)

    def test_podman_no_host_internal(self):
        args = Namespace(**vars(self.base_args))
        engine = ramalama.engine.Engine(args)
        self.assertNotIn("--add-host", engine.exec_args)

    def test_docker_network_no_host_internal(self):
        args = Namespace(**vars(self.base_args))
        args.engine = "docker"
        args.network = "net"
        engine = ramalama.engine.Engine(args)
        self.assertNotIn("--add-host", engine.exec_args)

    def test_docker_host_internal(self):
        args = Namespace(**vars(self.base_args))
        args.engine = "docker"
        engine = ramalama.engine.Engine(args)
        self.assertIn("--add-host host.docker.internal=host-gateway", " ".join(engine.exec_args))

    def test_add_container_image_applies_engine_args_after_mounts(self):
        args = Namespace(**vars(self.base_args), engine_args=["--label=custom=1"])
        engine = ramalama.engine.Engine(args)
        engine.add_volume("/host/model", "/model")
        engine.add_container_image("my-image:latest", ["llama-server"])
        mount_index = engine.exec_args.index("-v")
        extras_index = engine.exec_args.index("--label=custom=1")
        image_index = engine.exec_args.index("my-image:latest")
        cmd_index = engine.exec_args.index("llama-server")
        self.assertLess(mount_index, extras_index)
        self.assertLess(extras_index, image_index)
        self.assertLess(image_index, cmd_index)

    @patch('ramalama.engine.run_cmd')
    def test_images(self, mock_run_cmd):
        mock_run_cmd.return_value.stdout = b"image1\nimage2\n"
        args = Namespace(engine="podman", debug=False, format="", noheading=False, notrunc=False)
        result = ramalama.engine.images(args)
        self.assertEqual(result, ["image1", "image2"])
        mock_run_cmd.assert_called_once()

    @patch('ramalama.engine.run_cmd')
    def test_containers(self, mock_run_cmd):
        mock_run_cmd.return_value.stdout = b"container1\ncontainer2\n"
        args = Namespace(engine="podman", debug=False, format="", noheading=False, notrunc=False)
        result = ramalama.engine.containers(args)
        self.assertEqual(result, ["container1", "container2"])
        mock_run_cmd.assert_called_once()

    def test_dry_run(self):
        with patch('sys.stdout') as mock_stdout:
            ramalama.engine.dry_run(["podman", "run", "--rm", "test-image"])
            mock_stdout.write.assert_called()

    @patch('ramalama.engine.run_cmd')
    def test_create_network(self, mock_run_cmd):
        args = Namespace(engine="podman", dryrun=False)
        name = ramalama.engine.create_network(args)
        self.assertTrue(name.startswith("ramalama-net-"))
        mock_run_cmd.assert_called_once_with(["podman", "network", "create", name])

    @patch('ramalama.engine.run_cmd')
    def test_create_network_dryrun_skips_create(self, mock_run_cmd):
        args = Namespace(engine="podman", dryrun=True)
        name = ramalama.engine.create_network(args)
        self.assertTrue(name.startswith("ramalama-net-"))
        mock_run_cmd.assert_not_called()

    def test_create_network_no_engine(self):
        args = Namespace(engine=None, dryrun=False)
        with self.assertRaises(ValueError):
            ramalama.engine.create_network(args)

    @patch('ramalama.engine.run_cmd')
    def test_remove_network_podman_forces(self, mock_run_cmd):
        args = Namespace(engine="podman")
        ramalama.engine.remove_network(args, "ramalama-net-abc")
        mock_run_cmd.assert_called_once_with(["podman", "network", "rm", "-f", "ramalama-net-abc"], ignore_all=True)

    @patch('ramalama.engine.run_cmd')
    def test_remove_network_docker_no_force(self, mock_run_cmd):
        args = Namespace(engine="docker")
        ramalama.engine.remove_network(args, "ramalama-net-abc")
        mock_run_cmd.assert_called_once_with(["docker", "network", "rm", "ramalama-net-abc"], ignore_all=True)

    @patch('ramalama.engine.run_cmd')
    def test_remove_network_empty_name_noop(self, mock_run_cmd):
        args = Namespace(engine="podman")
        ramalama.engine.remove_network(args, "")
        mock_run_cmd.assert_not_called()

    @patch('ramalama.engine.run_cmd')
    def test_remove_network_dryrun_skips_remove(self, mock_run_cmd):
        args = Namespace(engine="podman", dryrun=True)
        ramalama.engine.remove_network(args, "ramalama-net-abc")
        mock_run_cmd.assert_not_called()

    @patch('ramalama.engine.inspect', side_effect=CalledProcessError(125, "podman inspect"))
    @patch('ramalama.engine.run_cmd')
    def test_stop_container_podman_ignore(self, mock_run_cmd, mock_inspect):
        # podman inspect fails (exit 125) only when the container does not exist.
        # --ignore takes no value: "--ignore True" made podman also stop a container named "True".
        args = Namespace(engine="podman", ignore=True)
        ramalama.engine.stop_container(args, "ctr")
        mock_run_cmd.assert_called_once_with(["podman", "stop", "-t=0", "--ignore", "ctr"], ignore_stderr=False)

    @patch('ramalama.engine.inspect', return_value="")
    @patch('ramalama.engine.run_cmd')
    def test_stop_container_podman_ignore_remove(self, mock_run_cmd, mock_inspect):
        # podman inspect returns an empty Pod for an existing container that is not in a pod.
        args = Namespace(engine="podman", ignore=True)
        ramalama.engine.stop_container(args, "ctr", remove=True)
        self.assertEqual(
            mock_run_cmd.call_args_list,
            [
                call(["podman", "stop", "-t=0", "--ignore", "ctr"], ignore_stderr=False),
                call(["podman", "rm", "--ignore", "ctr"], ignore_stderr=False),
            ],
        )

    @patch('ramalama.engine.inspect', side_effect=CalledProcessError(1, "docker inspect"))
    @patch('ramalama.engine.run_cmd', side_effect=CalledProcessError(1, "docker stop"))
    def test_stop_container_docker_ignore_missing(self, mock_run_cmd, mock_inspect):
        # docker inspect fails for every container (Docker has no .Pod), and docker stop exits 1
        # for a missing one. Docker has no --ignore, so the error is hidden and rm is skipped.
        args = Namespace(engine="docker", ignore=True)
        ramalama.engine.stop_container(args, "ctr", remove=True)
        mock_run_cmd.assert_called_once_with(["docker", "stop", "-t=0", "ctr"], ignore_stderr=True)

    @patch('ramalama.engine.inspect', side_effect=CalledProcessError(125, "podman inspect"))
    @patch('ramalama.engine.run_cmd', side_effect=CalledProcessError(125, "podman stop"))
    def test_stop_container_podman_missing_raises(self, mock_run_cmd, mock_inspect):
        # Without --ignore, podman stop exits 125 for a missing container and the error is raised.
        args = Namespace(engine="podman", ignore=False)
        with self.assertRaises(CalledProcessError):
            ramalama.engine.stop_container(args, "ctr")
        mock_run_cmd.assert_called_once_with(["podman", "stop", "-t=0", "ctr"], ignore_stderr=False)

    @patch('ramalama.engine.inspect', return_value="pod-id")
    @patch('ramalama.engine.run_cmd')
    def test_stop_container_podman_pod_remove(self, mock_run_cmd, mock_inspect):
        # podman inspect returns the pod id for a container in a pod. "pod rm --force" also removes
        # the container, so no separate stop or rm runs.
        args = Namespace(engine="podman", ignore=True)
        ramalama.engine.stop_container(args, "ctr", remove=True)
        mock_inspect.assert_called_once_with(args, "ctr", format="{{ .Pod }}", ignore_stderr=True)
        mock_run_cmd.assert_called_once_with(
            ["podman", "pod", "rm", "-t=0", "--ignore", "--force", "pod-id"], ignore_stderr=False
        )


@pytest.mark.parametrize(
    "host, port, expected_port_arg",
    [
        # Default :: omits host prefix
        ("::", "8080", "8080:8080"),
        # IPv4 host uses bare host prefix
        ("127.0.0.1", "8080", "127.0.0.1:8080:8080"),
        # IPv6 host gets bracketed
        ("::1", "8080", "[::1]:8080:8080"),
        ("fe80::1", "3000", "[fe80::1]:3000:3000"),
        # Port range passthrough with default host
        ("::", "8080:8081", "8080:8081"),
        # Port range with IPv4 host
        ("127.0.0.1", "8080:8081", "127.0.0.1:8080:8081"),
        # Port range with IPv6 host
        ("::1", "8080:8081", "[::1]:8080:8081"),
        # Explicit None host omits host prefix like IPv6 wildcard
        (None, "8080", "8080:8080"),
    ],
    ids=[
        "default-ipv6-wildcard",
        "ipv4-host",
        "ipv6-loopback",
        "ipv6-link-local",
        "port-range-default",
        "port-range-ipv4",
        "port-range-ipv6",
        "none-host",
    ],
)
@patch("ramalama.host_utils.platform.system", return_value="Linux")
def test_add_port_with_host(mock_system, host, port, expected_port_arg):
    base_args = Namespace(
        engine="podman",
        debug=False,
        dryrun=False,
        pull="never",
        image="test-image:latest",
        quiet=True,
        selinux=False,
        host=host,
        port=port,
    )
    engine = ramalama.engine.Engine(base_args)
    p_index = engine.exec_args.index("-p")
    assert engine.exec_args[p_index + 1] == expected_port_arg


@pytest.mark.parametrize("system", ["Darwin", "Windows"])
@pytest.mark.parametrize(
    "host, port, expected_port_arg",
    [
        # On VM-backed engines a loopback host must publish on all interfaces
        # inside the VM so the host proxy (e.g. gvproxy) can reach it.
        ("127.0.0.1", "8080", "8080:8080"),
        ("::1", "8080", "8080:8080"),
        ("localhost", "8080", "8080:8080"),
        # Non-loopback hosts keep their explicit prefix.
        ("::", "8080", "8080:8080"),
        ("192.168.1.100", "8080", "192.168.1.100:8080:8080"),
    ],
    ids=["ipv4-loopback", "ipv6-loopback", "localhost", "ipv6-wildcard", "explicit-ip"],
)
def test_add_port_with_host_on_vm_engine(system, host, port, expected_port_arg):
    base_args = Namespace(
        engine="podman",
        debug=False,
        dryrun=False,
        pull="never",
        image="test-image:latest",
        quiet=True,
        selinux=False,
        host=host,
        port=port,
    )
    with patch("ramalama.host_utils.platform.system", return_value=system):
        engine = ramalama.engine.Engine(base_args)
    p_index = engine.exec_args.index("-p")
    assert engine.exec_args[p_index + 1] == expected_port_arg


@patch("ramalama.engine.HTTPConnection")
def test_is_healthy_conn(mock_conn):
    args = Namespace(MODEL="themodel", name="thecontainer", port=8080, debug=False)
    ramalama.engine.is_healthy(args, model_name="themodel")
    mock_conn.assert_called_once_with("127.0.0.1", args.port, timeout=3)


@pytest.mark.parametrize(
    "host, expected_host",
    [
        pytest.param("0.0.0.0", "127.0.0.1", id="ipv4-wildcard"),
        pytest.param("::", "127.0.0.1", id="ipv6-wildcard"),
        pytest.param("[::]", "127.0.0.1", id="ipv6-wildcard-bracketed"),
        pytest.param("192.168.1.100", "192.168.1.100", id="ipv4-host"),
        pytest.param("::1", "::1", id="ipv6-loopback"),
        pytest.param(None, "127.0.0.1", id="none-host"),
    ],
)
@patch("ramalama.engine.HTTPConnection")
def test_is_healthy_uses_host_arg(mock_conn, host, expected_host):
    args = Namespace(MODEL="themodel", name="thecontainer", port=8080, debug=False, host=host)
    ramalama.engine.is_healthy(args, model_name="themodel")
    mock_conn.assert_called_once_with(expected_host, args.port, timeout=3)


@patch("ramalama.engine.HTTPConnection")
@patch("ramalama.engine.HTTPSConnection")
def test_is_healthy_over_tls(mock_https_conn, mock_conn):
    """A server serving HTTPS is probed over HTTPS, without verifying the
    certificate it was just handed."""
    args = Namespace(
        MODEL="themodel",
        name="thecontainer",
        port=8080,
        debug=False,
        tls_cert_file="/host/certs/tls.crt",
        tls_key_file="/host/certs/tls.key",
    )
    ramalama.engine.is_healthy(args, model_name="themodel")

    mock_conn.assert_not_called()
    mock_https_conn.assert_called_once()
    call_args, call_kwargs = mock_https_conn.call_args
    assert call_args == ("127.0.0.1", args.port)
    assert call_kwargs["context"].verify_mode == ssl.CERT_NONE


@pytest.mark.parametrize(
    "health_status, models_status, models_body, models_msg",
    [
        pytest.param(503, None, "", "", id="health api returns 503 loading"),
        pytest.param(200, 500, "", "status code 500: entropy", id="models api returns 500 error"),
        pytest.param(404, 500, "", "status code 500: entropy", id="no health api, models api returns 500 error"),
        pytest.param(200, 200, "", "empty response", id="health ok, models api empty response"),
        pytest.param(200, 200, "{}", "does not include a model list", id="health ok, models api no models listed"),
        pytest.param(
            200, 200, '{"models": []}', 'does not include "themodel"', id="health ok, models api no models listed"
        ),
        pytest.param(
            200,
            200,
            '{"models": [{"name": "somemodel"}]}',
            'does not include "themodel"',
            id="health ok, models api missing the model",
        ),
    ],
)
@patch("ramalama.engine.logger.debug")
@patch("ramalama.engine.HTTPConnection")
def test_is_healthy_fail(mock_conn, mock_debug, health_status, models_status, models_body, models_msg):
    mock_health_resp = Mock(status=health_status, reason="unavailable")
    responses = [mock_health_resp]
    if models_status is not None:
        mock_models_resp = Mock(status=models_status, reason="entropy")
        mock_models_resp.read.return_value = models_body
        responses.append(mock_models_resp)
    mock_conn.return_value.getresponse.side_effect = responses
    args = Namespace(MODEL="themodel", name="thecontainer", port=8080, debug=False)
    assert not ramalama.engine.is_healthy(args, model_name="themodel")
    assert mock_conn.return_value.getresponse.call_count == len(responses)
    if len(responses) > 1:
        assert models_msg in mock_debug.call_args.args[0]


@patch("ramalama.engine.HTTPConnection")
def test_is_healthy_unicode_fail(mock_conn):
    mock_health_resp = Mock(status=200)
    mock_models_resp = Mock(status=200)
    mock_models_resp.read.return_value = b'{"extended_ascii_ae": "\xe6"}'
    mock_conn.return_value.getresponse.side_effect = [mock_health_resp, mock_models_resp]
    args = Namespace(name="thecontainer", port=8080, debug=False)
    with pytest.raises(UnicodeDecodeError):
        ramalama.engine.is_healthy(args, model_name="themodel")
    assert mock_conn.return_value.getresponse.call_count == 2


@pytest.mark.parametrize(
    "health_status",
    [
        pytest.param(200, id="health api ok"),
        pytest.param(404, id="no health api"),
    ],
)
@patch("ramalama.engine.logger.debug")
@patch("ramalama.engine.HTTPConnection")
def test_is_healthy_success(mock_conn, mock_debug, health_status):
    mock_health_resp = Mock(status=health_status)
    mock_models_resp = Mock(status=200)
    mock_models_resp.read.return_value = '{"models": [{"name": "themodel"}]}'
    mock_conn.return_value.getresponse.side_effect = [mock_health_resp, mock_models_resp]
    args = Namespace(MODEL="themodel", name="thecontainer", port=8080, debug=False)
    assert ramalama.engine.is_healthy(args, model_name="themodel")
    assert mock_conn.return_value.getresponse.call_count == 2
    assert mock_debug.call_args.args[0] == "llama.cpp server is ready"


@pytest.mark.parametrize(
    "status, ok",
    [
        (500, False),
        (404, False),
        (200, True),
    ],
)
@patch("ramalama.engine.HTTPConnection")
def test_is_healthy_vllm(mock_conn, status, ok):
    mock_resp = mock_conn.return_value.getresponse.return_value
    mock_resp.status = status
    args = Namespace(MODEL="themodel", name="thecontainer", port=8080, debug=False, runtime="vllm")
    config = ramalama.engine.ActiveConfig()
    with patch.object(config, "runtime", "vllm"):
        assert ramalama.engine.is_healthy(args) == ok
        assert mock_conn.return_value.mock_calls[0].args == ('GET', '/ping')


@pytest.mark.parametrize(
    "exc",
    [
        (ConnectionError("conn")),
        (HTTPException("http")),
        (UnicodeDecodeError("utf-8", b'\xe6', 0, 1, "invalid")),
        (JSONDecodeError("json", "resp", 0)),
        # A server serving HTTPS is not listening yet.
        (ssl.SSLError("ssl")),
    ],
)
@patch("ramalama.engine.logs", return_value="container logs...")
def test_wait_for_healthy_error(mock_logs, exc):

    def healthy_func(args):
        raise exc

    args = Namespace(name="thecontainer", debug=True, engine="podman")
    with pytest.raises(TimeoutExpired):
        ramalama.engine.wait_for_healthy(args, healthy_func, timeout=1)
    mock_logs.assert_called_once()


@patch("ramalama.engine.logs", return_value="container logs...")
def test_wait_for_healthy_timeout(mock_logs):

    def healthy_func(args):
        return True

    args = Namespace(name="thecontainer", debug=True, engine="podman")
    with pytest.raises(TimeoutExpired, match="timed out after 0 seconds"):
        ramalama.engine.wait_for_healthy(args, healthy_func, timeout=0)
    mock_logs.assert_called_once()


def test_wait_for_healthy_success():

    def healthy_func(args):
        return True

    args = Namespace(name="thecontainer", debug=False)
    ramalama.engine.wait_for_healthy(args, healthy_func, timeout=1)


if __name__ == '__main__':
    unittest.main()
