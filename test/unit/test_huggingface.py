import os
import tempfile
from unittest.mock import patch

from ramalama.transports.huggingface import huggingface_endpoint, huggingface_token, huggingface_token_path


def test_huggingface_endpoint_default() -> None:
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("HF_ENDPOINT", None)
        assert huggingface_endpoint() == "https://huggingface.co"


def test_huggingface_endpoint_from_env_empty() -> None:
    with patch.dict(os.environ, {"HF_ENDPOINT": ""}):
        assert huggingface_endpoint() == "https://huggingface.co"


def test_huggingface_endpoint_from_env() -> None:
    with patch.dict(os.environ, {"HF_ENDPOINT": "https://my-mirror.example.com"}):
        assert huggingface_endpoint() == "https://my-mirror.example.com"


def test_huggingface_endpoint_strips_trailing_slash() -> None:
    with patch.dict(os.environ, {"HF_ENDPOINT": "https://my-mirror.example.com/"}):
        assert huggingface_endpoint() == "https://my-mirror.example.com"


def test_huggingface_token_from_env() -> None:
    with patch.dict(os.environ, {"HF_TOKEN": "hf_test_env_token"}):
        assert huggingface_token() == "hf_test_env_token"


def test_huggingface_token_env_takes_precedence_over_file() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        token_path = os.path.join(tmpdir, "token")
        with open(token_path, "w") as f:
            f.write("hf_file_token\n")
        with (
            patch.dict(os.environ, {"HF_TOKEN": "hf_env_token"}),
            patch("ramalama.transports.huggingface.os.path.expanduser", return_value=token_path),
        ):
            assert huggingface_token() == "hf_env_token"


def test_huggingface_token_from_cached_file() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        token_path = os.path.join(tmpdir, "token")
        with open(token_path, "w") as f:
            f.write("hf_cached_token\n")
        with (
            patch.dict(os.environ, {}, clear=False),
            patch("ramalama.transports.huggingface.os.path.expanduser", return_value=token_path),
        ):
            os.environ.pop("HF_TOKEN", None)
            assert huggingface_token() == "hf_cached_token"


def test_huggingface_token_file_whitespace_stripped() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        token_path = os.path.join(tmpdir, "token")
        with open(token_path, "w") as f:
            f.write("  hf_whitespace_token  \n")
        with (
            patch.dict(os.environ, {}, clear=False),
            patch("ramalama.transports.huggingface.os.path.expanduser", return_value=token_path),
        ):
            os.environ.pop("HF_TOKEN", None)
            assert huggingface_token() == "hf_whitespace_token"


def test_huggingface_token_empty_env_does_not_fallback_to_file() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        token_path = os.path.join(tmpdir, "token")
        with open(token_path, "w") as f:
            f.write("hf_file_token\n")
        with (
            patch.dict(os.environ, {"HF_TOKEN": ""}),
            patch("ramalama.transports.huggingface.os.path.expanduser", return_value=token_path),
        ):
            assert huggingface_token() is None


def test_huggingface_token_returns_none_when_no_source() -> None:
    with (
        patch.dict(os.environ, {}, clear=False),
        patch("ramalama.transports.huggingface.os.path.exists", return_value=False),
    ):
        os.environ.pop("HF_TOKEN", None)
        assert huggingface_token() is None


def test_huggingface_token_returns_none_on_file_read_error() -> None:
    with (
        patch.dict(os.environ, {}, clear=False),
        patch("ramalama.transports.huggingface.os.path.exists", return_value=True),
        patch("ramalama.transports.huggingface.os.path.expanduser", return_value="/nonexistent/path/token"),
        patch("builtins.open", side_effect=OSError("permission denied")),
    ):
        os.environ.pop("HF_TOKEN", None)
        assert huggingface_token() is None


def _write_token(directory: str, token: str) -> None:
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "token"), "w") as f:
        f.write(token + "\n")


def test_huggingface_token_from_hf_home() -> None:
    # `hf auth login` stores the token in $HF_HOME/token when HF_HOME is set
    with tempfile.TemporaryDirectory() as tmpdir:
        hf_home = os.path.join(tmpdir, "hf-home")
        _write_token(hf_home, "hf_home_token")
        with patch.dict(os.environ, {"HF_HOME": hf_home, "HOME": tmpdir}):
            for var in ("HF_TOKEN", "HF_TOKEN_PATH", "XDG_CACHE_HOME"):
                os.environ.pop(var, None)
            assert huggingface_token() == "hf_home_token"


def test_huggingface_token_from_hf_token_path() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        token_path = os.path.join(tmpdir, "custom-token")
        with open(token_path, "w") as f:
            f.write("hf_token_path_token\n")
        with patch.dict(os.environ, {"HF_TOKEN_PATH": token_path, "HOME": tmpdir}):
            for var in ("HF_TOKEN", "HF_HOME", "XDG_CACHE_HOME"):
                os.environ.pop(var, None)
            assert huggingface_token() == "hf_token_path_token"


def test_huggingface_token_from_xdg_cache_home() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        xdg_cache = os.path.join(tmpdir, "xdg-cache")
        _write_token(os.path.join(xdg_cache, "huggingface"), "hf_xdg_token")
        with patch.dict(os.environ, {"XDG_CACHE_HOME": xdg_cache, "HOME": tmpdir}):
            for var in ("HF_TOKEN", "HF_HOME", "HF_TOKEN_PATH"):
                os.environ.pop(var, None)
            assert huggingface_token() == "hf_xdg_token"


def test_huggingface_token_default_location() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_token(os.path.join(tmpdir, ".cache", "huggingface"), "hf_default_token")
        with patch.dict(os.environ, {"HOME": tmpdir}):
            for var in ("HF_TOKEN", "HF_HOME", "HF_TOKEN_PATH", "XDG_CACHE_HOME"):
                os.environ.pop(var, None)
            assert huggingface_token() == "hf_default_token"


def test_huggingface_token_path_expands_nested_variables() -> None:
    # HF_HOME is expanded before the token path is built from it, as in huggingface_hub
    with patch.dict(os.environ, {"HF_HOME": "$CACHE_ROOT", "CACHE_ROOT": "$HOME/hf", "HOME": "/home/user"}):
        os.environ.pop("HF_TOKEN_PATH", None)
        assert huggingface_token_path() == "/home/user/hf/token"


def test_huggingface_token_path_keeps_empty_values() -> None:
    # huggingface_hub applies its defaults only when a variable is unset
    with patch.dict(os.environ, {"HF_HOME": ""}):
        os.environ.pop("HF_TOKEN_PATH", None)
        assert huggingface_token_path() == "token"
