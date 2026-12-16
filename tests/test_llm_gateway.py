"""Mocked-transport tests for the BYOK gateway; no network is touched."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from scholarvoice import cli
from scholarvoice.llm_gateway import (
    CATALOG,
    GatewayError,
    KeyVault,
    LLMGateway,
    UsageLedger,
)

MASTER = bytes(range(32))


def make_gateway(
    tmp_path: Path,
    transport: Any,
    *,
    retries: int = 0,
    threshold: int = 1,
    sleeps: list[float] | None = None,
) -> tuple[LLMGateway, KeyVault, UsageLedger]:
    vault = KeyVault(tmp_path / "vault.json", MASTER)
    ledger = UsageLedger(tmp_path / "usage.jsonl")
    sink = sleeps if sleeps is not None else []
    gateway = LLMGateway(
        vault,
        ledger,
        transport=transport,
        sleep=sink.append,
        retries=retries,
        breaker_threshold=threshold,
        breaker_cooldown=3600,
        rng=random.Random(1),
    )
    return gateway, vault, ledger


def test_catalog_has_64_providers_and_every_kind() -> None:
    assert len(CATALOG) >= 64
    assert len({p.id for p in CATALOG}) == len(CATALOG)
    kinds = {p.kind for p in CATALOG}
    assert kinds == {"free", "cloud", "local", "custom"}
    assert all(p.base_url and p.wire for p in CATALOG)
    assert any("{base_url}" in p.base_url for p in CATALOG)


def test_vault_is_encrypted_at_rest_and_round_trips(tmp_path: Path) -> None:
    vault = KeyVault(tmp_path / "vault.json", MASTER)
    vault.set("openai", "sk-test-secret-value")
    raw = (tmp_path / "vault.json").read_text(encoding="utf-8")
    assert "sk-test-secret-value" not in raw
    payload = json.loads(raw)
    assert payload["algorithm"] == "AES-256-GCM"
    assert payload["entries"]["openai"]["nonce"]

    assert vault.get("openai") == "sk-test-secret-value"
    assert vault.providers() == ["openai"]
    with pytest.raises(GatewayError):
        KeyVault(tmp_path / "vault.json", bytes(32)).get("openai")
    assert vault.remove("openai") is True
    assert vault.get("openai") is None


def test_vault_rejects_unknown_provider(tmp_path: Path) -> None:
    vault = KeyVault(tmp_path / "vault.json", MASTER)
    with pytest.raises(GatewayError):
        vault.set("not-a-provider", "x")


def test_discovery_uses_live_models_then_curated_fallback(tmp_path: Path) -> None:
    def live(method: str, url: str, headers: dict[str, str], payload: Any,
             timeout: float) -> tuple[int, Any]:
        assert method == "GET"
        return 200, {"data": [{"id": "live-model-a"}, {"id": "live-model-b"}]}

    gateway, _, _ = make_gateway(tmp_path, live)
    result = gateway.discover_models("openai")
    assert result.source == "live"
    assert result.models == ["live-model-a", "live-model-b"]

    def down(method: str, url: str, headers: dict[str, str], payload: Any,
             timeout: float) -> tuple[int, Any]:
        return 503, {"error": "unavailable"}

    gateway, _, _ = make_gateway(tmp_path, down)
    result = gateway.discover_models("openai")
    assert result.source == "curated"
    assert result.models == list(CATALOG[0].models)
    assert "503" in result.error

    curated_only = gateway.discover_models("openai", refresh=False)
    assert curated_only.source == "curated"


def test_chain_falls_from_first_provider_to_second(tmp_path: Path) -> None:
    calls: list[str] = []

    def transport(method: str, url: str, headers: dict[str, str], payload: Any,
                  timeout: float) -> tuple[int, Any]:
        calls.append(url)
        if "api.openai.com" in url:
            return 500, {"error": "upstream exploded"}
        return 200, {"content": [{"text": "answered by anthropic"}]}

    gateway, vault, ledger = make_gateway(tmp_path, transport)
    vault.set("openai", "key-openai")
    vault.set("anthropic", "key-anthropic")
    answer = gateway.ask("hello", chain="openai:gpt-4.1-mini,anthropic:claude-sonnet-4-5")

    assert answer.provider == "anthropic"
    assert answer.text == "answered by anthropic"
    assert answer.mode == "live"
    assert "api.openai.com" in calls[0]
    assert answer.attempts[0]["status"] == "error"
    assert answer.attempts[1]["status"] == "ok"
    rows = ledger.tail(10)
    assert [row["status"] for row in rows] == ["error", "ok"]
    assert all("key-openai" not in json.dumps(row) for row in rows)


def test_backoff_retries_429_with_jitter_then_succeeds(tmp_path: Path) -> None:
    responses = iter([(429, {"error": "slow down"}), (429, {"error": "slow down"}),
                      (200, {"choices": [{"message": {"content": "finally"}}]})])
    sleeps: list[float] = []

    def transport(method: str, url: str, headers: dict[str, str], payload: Any,
                  timeout: float) -> tuple[int, Any]:
        return next(responses)

    gateway, vault, _ = make_gateway(tmp_path, transport, retries=2, sleeps=sleeps)
    vault.set("openai", "key")
    answer = gateway.ask("hello", chain="openai:gpt-4.1-mini")

    assert answer.text == "finally"
    assert len(sleeps) == 2
    assert all(0.5 * base <= delay <= 1.5 * base
               for base, delay in zip((1.0, 2.0), sleeps))


def test_circuit_breaker_skips_the_failed_provider(tmp_path: Path) -> None:
    calls: list[str] = []

    def transport(method: str, url: str, headers: dict[str, str], payload: Any,
                  timeout: float) -> tuple[int, Any]:
        calls.append(url)
        if "api.openai.com" in url:
            return 500, {}
        return 200, {"content": [{"text": "second"}]}

    gateway, vault, _ = make_gateway(tmp_path, transport, threshold=1)
    vault.set("openai", "k")
    vault.set("anthropic", "k")
    chain = "openai:gpt-4.1-mini,anthropic:claude-sonnet-4-5"
    gateway.ask("one", chain=chain)
    calls.clear()
    gateway.ask("two", chain=chain)

    assert calls and all("api.openai.com" not in url for url in calls)
    assert gateway.breaker.state("openai") == "open"


def test_missing_key_fails_without_network(tmp_path: Path) -> None:
    def transport(*args: Any, **kwargs: Any) -> tuple[int, Any]:
        raise AssertionError("transport must not be called without a key")

    gateway, _, ledger = make_gateway(tmp_path, transport)
    with pytest.raises(GatewayError):
        gateway.ask("hello", chain="openai:gpt-4.1-mini")
    rows = ledger.tail(5)
    assert [row["status"] for row in rows] == ["no-key"]


def test_offline_mode_is_explicit_and_deterministic(tmp_path: Path) -> None:
    def transport(*args: Any, **kwargs: Any) -> tuple[int, Any]:
        raise AssertionError("offline mode must not call the transport")

    gateway, _, ledger = make_gateway(tmp_path, transport)
    answer = gateway.ask("summarise", offline=True, context="line one\nline two\n\nline three")
    assert answer.mode == "offline-deterministic"
    assert "line one line two line three" in answer.text
    assert ledger.tail(1)[0]["mode"] == "offline-deterministic"


def test_all_providers_failed_with_context_returns_offline(tmp_path: Path) -> None:
    def transport(method: str, url: str, headers: dict[str, str], payload: Any,
                  timeout: float) -> tuple[int, Any]:
        return 502, {"error": "bad gateway"}

    gateway, vault, _ = make_gateway(tmp_path, transport, retries=0)
    vault.set("openai", "k")
    answer = gateway.ask("question", chain="openai:gpt-4.1-mini", context="cached notes")
    assert answer.mode == "offline-deterministic"
    assert answer.provider == "offline"
    assert answer.attempts[0]["status"] == "error"


def test_cli_lists_the_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.entrypoint(["llm", "providers", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] == len(CATALOG)
    assert payload["count"] >= 64
