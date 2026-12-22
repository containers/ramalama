from argparse import Namespace
from http.client import HTTPException
from unittest.mock import MagicMock

import pytest

import ramalama.plugins.runtimes.inference.rag.handler as handler
from ramalama.transports.api import APITransport


def _capture_report(args, all_serve_args, network_created, monkeypatch, *reason):
    lines: list[str] = []
    monkeypatch.setattr(handler, "perror", lambda *a, **k: lines.append(" ".join(str(x) for x in a)))
    handler._report_skipped_cleanup(args, all_serve_args, network_created, *reason)
    return lines


@pytest.mark.parametrize(
    "reason,expected",
    [
        # the flag responsible is named, so a debugging leftover is
        # distinguishable from a server backgrounded by --detach
        ((), "--skip-cleanup:"),
        (("--detach",), "--detach:"),
    ],
)
def test_report_skipped_cleanup_names_the_reason(reason, expected, monkeypatch):
    args = Namespace(engine="podman", network="ramalama-net-abc")
    lines = _capture_report(args, [Namespace(name="rag-embed")], True, monkeypatch, *reason)

    assert lines[0].startswith(expected)


@pytest.mark.parametrize(
    "engine,expected_net_rm",
    [
        # podman network rm supports -f to disconnect lingering containers
        ("podman", "podman network rm -f ramalama-net-abc"),
        # docker network rm has no -f flag; the suggested command must omit it
        ("docker", "docker network rm ramalama-net-abc"),
    ],
)
def test_report_skipped_cleanup_network_rm_flag(engine, expected_net_rm, monkeypatch):
    args = Namespace(engine=engine, network="ramalama-net-abc")
    serve_args = [Namespace(name="rag-embed"), Namespace(name="rag-docling")]
    lines = _capture_report(args, serve_args, network_created=True, monkeypatch=monkeypatch)

    cleanup = next(line for line in lines if line.startswith("clean up with:"))
    assert f"{engine} rm -f rag-embed rag-docling" in cleanup
    assert expected_net_rm in cleanup
    # docker must never be told to force-remove a network
    if engine == "docker":
        assert "network rm -f" not in cleanup


def test_report_skipped_cleanup_omits_network_when_not_created(monkeypatch):
    args = Namespace(engine="docker", network="ramalama-net-abc")
    serve_args = [Namespace(name="rag-embed")]
    lines = _capture_report(args, serve_args, network_created=False, monkeypatch=monkeypatch)

    cleanup = next(line for line in lines if line.startswith("clean up with:"))
    assert "network rm" not in cleanup
    assert "docker rm -f rag-embed" in cleanup


def test_cleanup_servers_dryrun_does_not_touch_engine(monkeypatch):
    # On a dry run nothing was started, so cleanup must not shell out to the
    # engine to stop/remove containers that never existed.
    calls = []
    monkeypatch.setattr(
        "ramalama.engine.stop_container",
        lambda *a, **k: calls.append(a),
    )
    args = Namespace(engine="podman", dryrun=True)
    serve_args = [Namespace(name="rag-embed"), Namespace(name="rag-docling")]

    handler._cleanup_servers(args, serve_args, [None, None])

    assert calls == []


def test_cleanup_servers_stops_containers_when_not_dryrun(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "ramalama.engine.stop_container",
        lambda stop_args, name, remove=False: calls.append((name, remove)),
    )
    args = Namespace(engine="podman", dryrun=False)
    serve_args = [Namespace(name="rag-embed"), Namespace(name="rag-docling")]

    handler._cleanup_servers(args, serve_args, [None, None])

    assert calls == [("rag-embed", True), ("rag-docling", True)]


def test_build_serve_args_forwards_rag_options(monkeypatch):
    fake_runtime = MagicMock()
    fake_runtime.get_runtime_config.return_value = Namespace(threads=6)
    monkeypatch.setattr("ramalama.plugins.loader.get_runtime", lambda name: fake_runtime)

    parent_args = Namespace(
        container=True,
        engine="podman",
        store="/tmp/store",
        dryrun=False,
        debug=True,
        image="quay.io/ramalama/ramalama:latest",
        pull="missing",
        network="ramalama-net-1",
        server_api_key="secret-key",
        ngl="99",
    )

    serve_args = handler._build_serve_args(
        parent_args,
        "hf://example/model",
        8123,
        runtime_args=["--embedding"],
        ctx_size=2048,
        cache_reuse=0,
    )

    assert serve_args.MODEL == "hf://example/model"
    assert serve_args.subcommand == "serve"
    assert serve_args.runtime == "llama.cpp"
    assert serve_args.host == "127.0.0.1"
    assert serve_args.port == "8123"
    assert serve_args.detach is True
    assert serve_args.webui == "off"
    assert serve_args.threads == 6
    assert serve_args.ngl == "99"
    assert serve_args.network == "ramalama-net-1"
    assert serve_args.server_api_key == "secret-key"
    assert serve_args.runtime_args == ["--embedding"]
    assert serve_args.ctx_size == 2048
    assert serve_args.cache_reuse == 0


def test_setup_rag_network_creates_network_and_assigns_host(monkeypatch):
    monkeypatch.setattr(handler, "create_network", lambda args: "ramalama-net-new")
    monkeypatch.setattr(handler, "genname", lambda: "ramalama_model_abc")
    args = Namespace(network=None, model_args=Namespace(name=None))

    created = handler._setup_rag_network(args)

    assert created is True
    assert args.network == "ramalama-net-new"
    assert args.model_args.network == "ramalama-net-new"
    assert args.model_args.name == "ramalama_model_abc"
    assert args.model_host == "ramalama_model_abc"


def test_setup_rag_network_preserves_user_network_and_model_name(monkeypatch):
    monkeypatch.setattr(
        handler,
        "create_network",
        lambda args: pytest.fail("create_network should not be called when --network is set"),
    )
    monkeypatch.setattr(
        handler,
        "genname",
        lambda: pytest.fail("genname should not be called when model_args.name is set"),
    )
    args = Namespace(network="user-net", model_args=Namespace(name="existing-model"))

    created = handler._setup_rag_network(args)

    assert created is False
    assert args.network == "user-net"
    assert args.model_args.network == "user-net"
    assert args.model_args.name == "existing-model"
    assert args.model_host == "existing-model"


def test_wait_for_server_retries_then_succeeds(monkeypatch):
    connections = []
    checks = iter([ConnectionError("not up"), HTTPException("incomplete"), False, True])

    class FakeConn:
        def __init__(self, host, port, timeout=None):
            self.host = host
            self.port = port
            self.timeout = timeout
            self.closed = False
            connections.append(self)

        def close(self):
            self.closed = True

    def fake_ready_check(conn, args, model_alias):
        result = next(checks)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(handler, "HTTPConnection", FakeConn)
    monkeypatch.setattr(handler.time, "sleep", lambda _: None)
    clock = iter([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    monkeypatch.setattr(handler.time, "monotonic", lambda: next(clock))

    plugin = MagicMock()
    plugin.service_ready_check.side_effect = fake_ready_check
    args = Namespace(name="rag-embed", port="8081")

    handler._wait_for_server(plugin, args, "embed-alias", timeout=10)

    assert len(connections) == 4
    assert all(c.closed for c in connections)


def test_wait_for_server_raises_timeout_error(monkeypatch):
    class FakeConn:
        def __init__(self, host, port, timeout=None):
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(handler, "HTTPConnection", FakeConn)
    monkeypatch.setattr(handler.time, "sleep", lambda _: None)
    clock = iter([0.0, 1.0, 6.0])
    monkeypatch.setattr(handler.time, "monotonic", lambda: next(clock))

    plugin = MagicMock()
    plugin.service_ready_check.return_value = False
    args = Namespace(name="rag-docling", port="8080")

    with pytest.raises(TimeoutError, match="Server rag-docling did not become ready on port 8080 within 5s"):
        handler._wait_for_server(plugin, args, "docling-alias", timeout=5)


def _make_rag_args(**overrides):
    defaults = dict(
        container=True,
        engine="podman",
        store="/tmp/store",
        dryrun=False,
        debug=False,
        image="quay.io/ramalama/ramalama:latest",
        rag_image="quay.io/ramalama/ramalama-rag:latest",
        pull="missing",
        network=None,
        DOCUMENTS=["./docs"],
        DESTINATION="localhost/myrag:latest",
        docling_model=handler.IMAGE_PARSER_MODEL,
        caption_images=None,
        ctx_size=8192,
        embed_ctx_size=0,
        skip_cleanup=False,
        quiet=False,
        ngl=None,
        threads=4,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def _patch_rag_handler_deps(monkeypatch, *, api_caption=False):
    events = {"ports": [], "networks_created": [], "networks_removed": [], "waited": [], "generated": [], "cleaned": []}
    ports = iter([8081, 8082, 8083])

    def fake_port(args, quiet=False, exclude=None):
        p = next(ports)
        events["ports"].append((p, list(exclude or [])))
        return p

    def fake_create_network(args):
        events["networks_created"].append(args.engine)
        return "ramalama-net-test"

    def fake_remove_network(args, network):
        events["networks_removed"].append(network)

    class FakeTransport:
        def __init__(self, model, serve_args):
            self.model = model
            self.model_alias = f"alias:{model}"
            self.serve_args = serve_args

        def ensure_model_exists(self, serve_args):
            pass

        def serve_nonblocking(self, serve_args, cmd):
            serve_args.name = f"ctr-{serve_args.port}"
            proc = MagicMock()
            proc.poll.return_value = None
            return proc

    def fake_new(model, serve_args):
        if api_caption and model == "openai://gpt-4o":
            return APITransport.__new__(APITransport)
        return FakeTransport(model, serve_args)

    class FakeRag:
        def __init__(self, target):
            self.target = target

        def generate(self, args, cmd):
            events["generated"].append((self.target, args.api_url, args.embed_url, args.caption_url, cmd))

    monkeypatch.setattr(handler, "set_accel_env_vars", lambda: None)
    monkeypatch.setattr(
        "ramalama.plugins.runtimes.inference.llama_cpp.LlamaCppPlugin._set_rag_api_key_env",
        lambda args: None,
    )
    monkeypatch.setattr(handler, "compute_serving_port", fake_port)
    monkeypatch.setattr(handler, "create_network", fake_create_network)
    monkeypatch.setattr(handler, "remove_network", fake_remove_network)
    monkeypatch.setattr(handler, "New", fake_new)
    monkeypatch.setattr(handler, "assemble_command", lambda args: ["mock-cmd"])
    monkeypatch.setattr(handler, "ensure_image", lambda engine, img, should_pull=True, quiet=False: img)
    monkeypatch.setattr(
        handler, "_wait_for_server", lambda plugin, sa, alias: events["waited"].append((sa.name, alias))
    )
    monkeypatch.setattr(
        handler,
        "_cleanup_servers",
        lambda args, all_sa, procs: events["cleaned"].append([sa.name for sa in all_sa]),
    )
    monkeypatch.setattr("ramalama.rag.Rag", FakeRag)
    return events


def test_rag_handler_requires_container():
    args = _make_rag_args(container=False)
    with pytest.raises(KeyError, match="--nocontainer"):
        handler.rag_handler(MagicMock(), args)


def test_rag_handler_happy_path_creates_and_cleans_up(monkeypatch):
    events = _patch_rag_handler_deps(monkeypatch)
    args = _make_rag_args()

    handler.rag_handler(MagicMock(), args)

    assert events["networks_created"] == ["podman"]
    assert events["networks_removed"] == ["ramalama-net-test"]
    assert events["waited"] == [
        ("ctr-8081", f"alias:{handler.IMAGE_PARSER_MODEL}"),
        ("ctr-8082", f"alias:{handler.EMBEDDING_MODEL}"),
    ]
    assert events["generated"] == [
        ("localhost/myrag:latest", "http://ctr-8081:8081", "http://ctr-8082:8082", None, ["mock-cmd"])
    ]
    assert events["cleaned"] == [["ctr-8081", "ctr-8082"]]


def test_rag_handler_preserves_user_network(monkeypatch):
    events = _patch_rag_handler_deps(monkeypatch)
    args = _make_rag_args(network="custom-net")

    handler.rag_handler(MagicMock(), args)

    assert events["networks_created"] == []
    assert events["networks_removed"] == []
    assert events["cleaned"] == [["ctr-8081", "ctr-8082"]]


def test_rag_handler_with_caption_images_starts_third_server(monkeypatch):
    events = _patch_rag_handler_deps(monkeypatch)
    args = _make_rag_args(caption_images="hf://example/caption")

    handler.rag_handler(MagicMock(), args)

    assert len(events["ports"]) == 3
    assert len(events["waited"]) == 3
    assert events["generated"][0][3] == "http://ctr-8083:8083"
    assert events["cleaned"] == [["ctr-8081", "ctr-8082", "ctr-8083"]]


def test_rag_handler_rejects_api_caption_model_and_cleans_up_network(monkeypatch):
    events = _patch_rag_handler_deps(monkeypatch, api_caption=True)
    args = _make_rag_args(caption_images="openai://gpt-4o")

    with pytest.raises(ValueError, match="API transport"):
        handler.rag_handler(MagicMock(), args)

    assert events["networks_created"] == ["podman"]
    assert events["networks_removed"] == ["ramalama-net-test"]
    assert events["generated"] == []


def test_rag_handler_skip_cleanup_skips_server_and_network_teardown(monkeypatch):
    events = _patch_rag_handler_deps(monkeypatch)
    reported = []
    monkeypatch.setattr(
        handler,
        "_report_skipped_cleanup",
        lambda args, all_sa, net_created: reported.append((len(all_sa), net_created)),
    )
    args = _make_rag_args(skip_cleanup=True)

    handler.rag_handler(MagicMock(), args)

    assert events["cleaned"] == []
    assert events["networks_removed"] == []
    assert reported == [(2, True)]


def test_rag_handler_dryrun_skips_wait_and_ensure_image(monkeypatch):
    events = _patch_rag_handler_deps(monkeypatch)
    monkeypatch.setattr(
        handler,
        "ensure_image",
        lambda *a, **k: pytest.fail("ensure_image should not run during dryrun"),
    )
    args = _make_rag_args(dryrun=True)

    handler.rag_handler(MagicMock(), args)

    assert events["waited"] == []
    assert len(events["generated"]) == 1
