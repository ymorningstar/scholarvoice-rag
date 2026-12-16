"""Universal bring-your-own-key (BYOK) LLM gateway.

Self-contained: provider catalog, AES-256-GCM key vault, model discovery,
ordered fallback chains, circuit breaker, jittered retry, usage ledger, and
CLI wiring. No provider SDK is required; HTTP goes through urllib, and the
transport is injectable so tests never touch the network.

The catalog is a starting point, not a promise: endpoints, free tiers, and
model names move. Use ``llm models <provider>`` (live discovery with a
curated fallback) and override the base URL by registering your own
``custom`` provider. Inference is real when a key is configured; when no
provider can answer, ``--offline`` produces an explicit deterministic
summary instead of pretending a model replied.
"""

from __future__ import annotations

import argparse
import base64
import getpass
import json
import os
import random
import secrets
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

APP_NAME = "scholarvoice"
DEFAULT_CHAIN = "openai:gpt-4.1-mini,anthropic:claude-sonnet-4-5,ollama:llama3.2"
MAX_PROMPT_CHARS = 200_000


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    kind: str  # free | cloud | local | custom
    base_url: str
    wire: str  # openai | anthropic | google | ollama
    env: str
    models: tuple[str, ...]
    note: str = ""


# id, label, kind, base_url, wire, env, curated models, note
_CATALOG_ROWS: tuple[tuple[str, str, str, str, str, str, str, str], ...] = (
    ("openai", "OpenAI", "cloud", "https://api.openai.com/v1", "openai", "OPENAI_API_KEY", "gpt-4.1-mini,gpt-4o-mini,o4-mini", "flagship"),
    ("anthropic", "Anthropic", "cloud", "https://api.anthropic.com/v1", "anthropic", "ANTHROPIC_API_KEY", "claude-sonnet-4-5,claude-haiku-4-5", "flagship"),
    ("google", "Google Gemini", "free", "https://generativelanguage.googleapis.com/v1beta", "google", "GEMINI_API_KEY", "gemini-2.5-flash,gemini-2.5-pro", "free tier"),
    ("azure-openai", "Azure OpenAI", "cloud", "https://{resource}.openai.azure.com/openai/v1", "openai", "AZURE_OPENAI_API_KEY", "gpt-4o-mini,gpt-4.1", "set base URL"),
    ("aws-bedrock", "AWS Bedrock", "cloud", "https://bedrock-runtime.{region}.amazonaws.com", "openai", "AWS_ACCESS_KEY_ID", "anthropic.claude-3-5-sonnet-v2", "SigV4 not built in"),
    ("mistral", "Mistral AI", "free", "https://api.mistral.ai/v1", "openai", "MISTRAL_API_KEY", "mistral-large-latest,mistral-small-latest", "free tier"),
    ("cohere", "Cohere", "cloud", "https://api.cohere.ai/compatibility/v1", "openai", "COHERE_API_KEY", "command-r-plus-08-2024", "compat API"),
    ("groq", "Groq", "free", "https://api.groq.com/openai/v1", "openai", "GROQ_API_KEY", "llama-3.3-70b-versatile,llama-3.1-8b-instant", "free tier"),
    ("together", "Together AI", "cloud", "https://api.together.xyz/v1", "openai", "TOGETHER_API_KEY", "meta-llama/Llama-3.3-70B-Instruct-Turbo", ""),
    ("fireworks", "Fireworks AI", "cloud", "https://api.fireworks.ai/inference/v1", "openai", "FIREWORKS_API_KEY", "accounts/fireworks/models/llama-v3p3-70b-instruct", ""),
    ("deepinfra", "DeepInfra", "cloud", "https://api.deepinfra.com/v1/openai", "openai", "DEEPINFRA_API_KEY", "meta-llama/Llama-3.3-70B-Instruct", ""),
    ("openrouter", "OpenRouter", "free", "https://openrouter.ai/api/v1", "openai", "OPENROUTER_API_KEY", "openrouter/auto,deepseek/deepseek-chat", "free models available"),
    ("novita", "Novita AI", "free", "https://api.novita.ai/v3/openai", "openai", "NOVITA_API_KEY", "deepseek/deepseek-v3", "free credits"),
    ("hyperbolic", "Hyperbolic", "cloud", "https://api.hyperbolic.xyz/v1", "openai", "HYPERBOLIC_API_KEY", "meta-llama/Llama-3.3-70B-Instruct", ""),
    ("lambda", "Lambda Labs", "cloud", "https://api.lambdalabs.com/v1", "openai", "LAMBDA_API_KEY", "llama3.3-70b-instruct-fp8", ""),
    ("baseten", "Baseten", "cloud", "https://inference.baseten.co/v1", "openai", "BASETEN_API_KEY", "llama-3-3-70b-instruct", ""),
    ("nebius", "Nebius AI Studio", "free", "https://api.studio.nebius.ai/v1", "openai", "NEBIUS_API_KEY", "meta-llama/Llama-3.3-70B-Instruct", "free tier"),
    ("cerebras", "Cerebras", "free", "https://api.cerebras.ai/v1", "openai", "CEREBRAS_API_KEY", "llama3.3-70b", "free tier"),
    ("sambanova", "SambaNova", "free", "https://api.sambanova.ai/v1", "openai", "SAMBANOVA_API_KEY", "Meta-Llama-3.3-70B-Instruct", "free tier"),
    ("perplexity", "Perplexity", "cloud", "https://api.perplexity.ai", "openai", "PPLX_API_KEY", "sonar,sonar-pro", "search-grounded"),
    ("xai", "xAI", "cloud", "https://api.x.ai/v1", "openai", "XAI_API_KEY", "grok-3-mini,grok-4", ""),
    ("deepseek", "DeepSeek", "cloud", "https://api.deepseek.com/v1", "openai", "DEEPSEEK_API_KEY", "deepseek-chat,deepseek-reasoner", ""),
    ("moonshot", "Moonshot Kimi", "cloud", "https://api.moonshot.cn/v1", "openai", "MOONSHOT_API_KEY", "moonshot-v1-8k,kimi-k2", "China"),
    ("zhipu", "Zhipu GLM", "free", "https://open.bigmodel.cn/api/paas/v4", "openai", "ZHIPU_API_KEY", "glm-4-flash,glm-4-plus", "free flash tier"),
    ("minimax", "MiniMax", "cloud", "https://api.minimax.chat/v1", "openai", "MINIMAX_API_KEY", "abab6.5s-chat", "China"),
    ("dashscope", "Alibaba Qwen", "cloud", "https://dashscope.aliyuncs.com/compatible-mode/v1", "openai", "DASHSCOPE_API_KEY", "qwen-plus,qwen-max", "China/global"),
    ("baidu-qianfan", "Baidu Qianfan", "cloud", "https://qianfan.baidubce.com/v2", "openai", "QIANFAN_API_KEY", "ernie-4.0-8k", "China"),
    ("volcengine", "ByteDance Ark", "cloud", "https://ark.cn-beijing.volces.com/api/v3", "openai", "ARK_API_KEY", "doubao-pro-32k", "China"),
    ("yi", "01.AI Yi", "cloud", "https://api.lingyiwanwu.com/v1", "openai", "YI_API_KEY", "yi-lightning,yi-large", "China"),
    ("baichuan", "Baichuan", "cloud", "https://api.baichuan-ai.com/v1", "openai", "BAICHUAN_API_KEY", "Baichuan4", "China"),
    ("stepfun", "StepFun", "cloud", "https://api.stepfun.com/v1", "openai", "STEPFUN_API_KEY", "step-2-16k", "China"),
    ("siliconflow", "SiliconFlow", "free", "https://api.siliconflow.cn/v1", "openai", "SILICONFLOW_API_KEY", "Qwen/Qwen2.5-72B-Instruct", "free models"),
    ("upstage", "Upstage", "cloud", "https://api.upstage.ai/v1", "openai", "UPSTAGE_API_KEY", "solar-pro", "Korea"),
    ("naver", "Naver HyperCLOVA", "cloud", "https://clovastudio.stream.ntruss.com/v1/openai", "openai", "NAVER_API_KEY", "HCX-003", "Korea"),
    ("kakao", "Kakao", "cloud", "https://api.kakao.com/v1", "openai", "KAKAO_API_KEY", "kakao-llm", "Korea"),
    ("sarvam", "Sarvam AI", "cloud", "https://api.sarvam.ai/v1", "openai", "SARVAM_API_KEY", "sarvam-m", "India"),
    ("krutrim", "Krutrim", "cloud", "https://cloud.olakrutrim.com/v1", "openai", "KRUTRIM_API_KEY", "krutrim-2", "India"),
    ("ai21", "AI21 Labs", "cloud", "https://api.ai21.com/studio/v1", "openai", "AI21_API_KEY", "jamba-1.5-mini", "Israel"),
    ("aleph-alpha", "Aleph Alpha", "cloud", "https://api.aleph-alpha.com", "openai", "ALEPH_ALPHA_API_KEY", "llama-3.1-70b-instruct", "EU"),
    ("writer", "Writer Palmyra", "cloud", "https://api.writer.com/v1", "openai", "WRITER_API_KEY", "palmyra-x-004", ""),
    ("ibm-watsonx", "IBM watsonx", "cloud", "https://{region}.ml.cloud.ibm.com/ml/v1", "openai", "IBM_API_KEY", "ibm/granite-3-8b-instruct", "set base URL"),
    ("databricks", "Databricks", "cloud", "https://{workspace}.cloud.databricks.com/serving-endpoints", "openai", "DATABRICKS_TOKEN", "databricks-meta-llama-3-3-70b", "set base URL"),
    ("snowflake", "Snowflake Cortex", "cloud", "https://{account}.snowflakecomputing.com/api/v2/cortex", "openai", "SNOWFLAKE_TOKEN", "llama3.3-70b", "set base URL"),
    ("nvidia-nim", "NVIDIA NIM", "free", "https://integrate.api.nvidia.com/v1", "openai", "NVIDIA_API_KEY", "meta/llama-3.3-70b-instruct", "free credits"),
    ("cloudflare", "Cloudflare Workers AI", "free", "https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1", "openai", "CLOUDFLARE_API_TOKEN", "@cf/meta/llama-3.3-70b-instruct-fp8-fast", "free tier"),
    ("github-models", "GitHub Models", "free", "https://models.inference.ai.azure.com", "openai", "GITHUB_TOKEN", "gpt-4o-mini,Llama-3.3-70B-Instruct", "free with GitHub token"),
    ("replicate", "Replicate", "cloud", "https://api.replicate.com/v1", "openai", "REPLICATE_API_TOKEN", "meta/llama-3.3-70b-instruct", "predictions API"),
    ("huggingface", "Hugging Face", "free", "https://api-inference.huggingface.co/v1", "openai", "HF_TOKEN", "meta-llama/Llama-3.3-70B-Instruct", "router"),
    ("fal", "fal.ai", "cloud", "https://fal.run", "openai", "FAL_KEY", "fal-ai/any-llm", ""),
    ("portkey", "Portkey", "cloud", "https://api.portkey.ai/v1", "openai", "PORTKEY_API_KEY", "gpt-4o-mini", "routing gateway"),
    ("helicone", "Helicone", "cloud", "https://oai.helicone.ai/v1", "openai", "HELICONE_API_KEY", "gpt-4o-mini", "observability gateway"),
    ("litellm", "LiteLLM proxy", "custom", "http://127.0.0.1:4000/v1", "openai", "LITELLM_API_KEY", "gpt-4o-mini", "self-hosted router"),
    ("unify", "Unify", "cloud", "https://api.unify.ai/v0", "openai", "UNIFY_API_KEY", "gpt-4o-mini@openai", "router"),
    ("eden-ai", "Eden AI", "cloud", "https://api.edenai.run/v2", "openai", "EDEN_API_KEY", "openai/gpt-4o-mini", "aggregator"),
    ("aimlapi", "AI/ML API", "cloud", "https://api.aimlapi.com/v1", "openai", "AIMLAPI_KEY", "gpt-4o-mini", "aggregator"),
    ("chutes", "Chutes", "free", "https://llm.chutes.ai/v1", "openai", "CHUTES_API_KEY", "deepseek-ai/DeepSeek-V3", "decentralised"),
    ("requesty", "Requesty", "cloud", "https://router.requesty.ai/v1", "openai", "REQUESTY_API_KEY", "openai/gpt-4o-mini", "router"),
    ("voyage", "Voyage AI", "cloud", "https://api.voyageai.com/v1", "openai", "VOYAGE_API_KEY", "voyage-3", "embeddings + chat"),
    ("jina", "Jina AI", "free", "https://api.jina.ai/v1", "openai", "JINA_API_KEY", "jina-chat", "embeddings + chat"),
    ("nomic", "Nomic", "free", "https://atlas.nomic.ai/v1", "openai", "NOMIC_API_KEY", "nomic-embed-text", "embeddings"),
    ("ollama-cloud", "Ollama Cloud", "cloud", "https://ollama.com/v1", "openai", "OLLAMA_API_KEY", "gpt-oss:120b", "hosted Ollama"),
    ("codestral", "Mistral Codestral", "free", "https://codestral.mistral.ai/v1", "openai", "CODESTRAL_API_KEY", "codestral-latest", "code"),
    ("vertex-ai", "Google Vertex AI", "cloud", "https://{region}-aiplatform.googleapis.com/v1", "google", "GOOGLE_APPLICATION_CREDENTIALS", "gemini-2.5-flash", "service account"),
    ("ollama", "Ollama (local)", "local", "http://127.0.0.1:11434", "ollama", "", "llama3.2,qwen2.5-coder", "no key"),
    ("lmstudio", "LM Studio", "local", "http://127.0.0.1:1234/v1", "openai", "LMSTUDIO_API_KEY", "local-model", "no key by default"),
    ("llama-cpp", "llama.cpp server", "local", "http://127.0.0.1:8080/v1", "openai", "LLAMA_CPP_API_KEY", "local-model", "no key by default"),
    ("vllm", "vLLM", "local", "http://127.0.0.1:8000/v1", "openai", "VLLM_API_KEY", "local-model", ""),
    ("sglang", "SGLang", "local", "http://127.0.0.1:30000/v1", "openai", "SGLANG_API_KEY", "local-model", ""),
    ("localai", "LocalAI", "local", "http://127.0.0.1:8080/v1", "openai", "LOCALAI_API_KEY", "local-model", ""),
    ("jan", "Jan", "local", "http://127.0.0.1:1337/v1", "openai", "JAN_API_KEY", "local-model", ""),
    ("gpt4all", "GPT4All", "local", "http://127.0.0.1:4891/v1", "openai", "GPT4ALL_API_KEY", "local-model", ""),
    ("koboldcpp", "KoboldCpp", "local", "http://127.0.0.1:5001/api/v1", "openai", "KOBOLDCPP_API_KEY", "local-model", ""),
    ("textgen-webui", "Text Generation WebUI", "local", "http://127.0.0.1:5000/v1", "openai", "TEXTGEN_API_KEY", "local-model", ""),
    ("tabby", "Tabby", "local", "http://127.0.0.1:8080/v1", "openai", "TABBY_API_KEY", "local-model", "code"),
    ("tgi", "Text Generation Inference", "local", "http://127.0.0.1:8080/v1", "openai", "TGI_API_KEY", "local-model", "Hugging Face TGI"),
    ("xinference", "Xinference", "local", "http://127.0.0.1:9997/v1", "openai", "XINFERENCE_API_KEY", "local-model", ""),
    ("ramalama", "RamaLama", "local", "http://127.0.0.1:8080/v1", "openai", "", "local-model", "containerised"),
    ("docker-model", "Docker Model Runner", "local", "http://localhost:12434/engines/v1", "openai", "", "local-model", ""),
    ("lemonade", "Lemonade", "local", "http://localhost:8000/api/v1", "openai", "LEMONADE_API_KEY", "local-model", ""),
    ("open-webui", "Open WebUI", "local", "http://localhost:3000/api", "openai", "OPENWEBUI_API_KEY", "local-model", ""),
    ("llama-swap", "llama-swap", "local", "http://127.0.0.1:9090/v1", "openai", "", "local-model", ""),
    ("anythingllm", "AnythingLLM", "local", "http://localhost:3001/api/v1", "openai", "ANYTHINGLLM_API_KEY", "local-model", ""),
    ("librechat", "LibreChat", "local", "http://localhost:3080/api", "openai", "LIBRECHAT_API_KEY", "local-model", ""),
    ("msty", "Msty", "local", "http://localhost:1080/v1", "openai", "", "local-model", ""),
    ("custom", "Custom endpoint", "custom", "{base_url}", "openai", "CUSTOM_API_KEY", "your-model", "set --base"),
)

CATALOG: tuple[Provider, ...] = tuple(
    Provider(row[0], row[1], row[2], row[3], row[4], row[5], tuple(row[6].split(",")), row[7])
    for row in _CATALOG_ROWS
)
BY_ID: dict[str, Provider] = {p.id: p for p in CATALOG}


class GatewayError(RuntimeError):
    """Raised when no provider in the chain could answer and offline is off."""


@dataclass
class Discovery:
    provider: str
    models: list[str]
    source: str  # live | curated
    error: str = ""


@dataclass
class Answer:
    text: str
    provider: str
    model: str
    mode: str  # live | offline-deterministic
    attempts: list[dict[str, Any]] = field(default_factory=list)
    tokens: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "provider": self.provider,
            "model": self.model,
            "mode": self.mode,
            "attempts": self.attempts,
            "tokens": self.tokens,
            "latency_ms": round(self.latency_ms, 3),
        }


# ---------------------------------------------------------------- key vault

def _decode_master(value: str) -> bytes:
    value = value.strip()
    try:
        raw = bytes.fromhex(value)
        if len(raw) == 32:
            return raw
    except ValueError:
        pass
    try:
        raw = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
        if len(raw) == 32:
            return raw
    except (ValueError, TypeError):
        pass
    raise GatewayError("LLM_VAULT_KEY must be 32 bytes as hex (64 chars) or base64")


def _load_master(vault_path: Path) -> bytes:
    env = os.environ.get("LLM_VAULT_KEY")
    if env:
        return _decode_master(env)
    key_path = vault_path.with_suffix(".key")
    if key_path.exists():
        return bytes.fromhex(key_path.read_text(encoding="utf-8").strip())
    master = secrets.token_bytes(32)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(master.hex(), encoding="utf-8")
    try:
        key_path.chmod(0o600)
    except OSError:
        pass
    return master


class KeyVault:
    """Provider keys encrypted at rest with AES-256-GCM."""

    def __init__(self, path: Path | str, master_key: bytes | None = None) -> None:
        self.path = Path(path)
        self.master = master_key or _load_master(self.path)
        self._aes = AESGCM(self.master)

    def _read(self) -> dict[str, dict[str, str]]:
        if not self.path.exists():
            return {}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        return dict(payload.get("entries", {}))

    def _write(self, entries: dict[str, dict[str, str]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "algorithm": "AES-256-GCM", "entries": entries}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def set(self, provider: str, key: str) -> None:
        if provider not in BY_ID:
            raise GatewayError(f"unknown provider '{provider}'")
        if not key.strip():
            raise GatewayError("empty key")
        nonce = os.urandom(12)
        ciphertext = self._aes.encrypt(nonce, key.encode("utf-8"), provider.encode("utf-8"))
        entries = self._read()
        entries[provider] = {
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
        }
        self._write(entries)

    def get(self, provider: str) -> str | None:
        entry = self._read().get(provider)
        if entry is None:
            return None
        nonce = base64.b64decode(entry["nonce"])
        ciphertext = base64.b64decode(entry["ciphertext"])
        try:
            return self._aes.decrypt(nonce, ciphertext, provider.encode("utf-8")).decode("utf-8")
        except Exception as exc:  # InvalidTag and friends
            raise GatewayError(f"vault entry for '{provider}' cannot be decrypted: {exc}") from exc

    def providers(self) -> list[str]:
        return sorted(self._read())

    def remove(self, provider: str) -> bool:
        entries = self._read()
        if provider not in entries:
            return False
        del entries[provider]
        self._write(entries)
        return True


# ------------------------------------------------------- breaker and ledger

class CircuitBreaker:
    def __init__(self, threshold: int = 3, cooldown: float = 30.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.threshold = threshold
        self.cooldown = cooldown
        self.clock = clock
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    def allow(self, provider: str) -> bool:
        until = self._open_until.get(provider, 0.0)
        if until and self.clock() < until:
            return False
        if until:
            self._open_until.pop(provider, None)
            self._failures[provider] = 0
        return True

    def success(self, provider: str) -> None:
        self._failures[provider] = 0
        self._open_until.pop(provider, None)

    def failure(self, provider: str) -> None:
        count = self._failures.get(provider, 0) + 1
        self._failures[provider] = count
        if count >= self.threshold:
            self._open_until[provider] = self.clock() + self.cooldown

    def state(self, provider: str) -> str:
        return "open" if not self.allow(provider) else "closed"


class UsageLedger:
    """Append-only JSONL of every attempt; never stores prompts or keys."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def record(self, entry: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **entry}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def tail(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()[-limit:]
        rows: list[dict[str, Any]] = []
        for line in lines:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows


# ------------------------------------------------------------------ transport

Transport = Callable[[str, str, dict[str, str], dict[str, Any] | None, float],
                     tuple[int, Any]]


def urllib_transport(method: str, url: str, headers: dict[str, str],
                     payload: dict[str, Any] | None, timeout: float) -> tuple[int, Any]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return int(response.status), json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return int(exc.code), json.loads(raw)
        except json.JSONDecodeError:
            return int(exc.code), raw.decode("utf-8", "replace")
    except urllib.error.URLError as exc:
        return 0, {"error": str(exc.reason)}


def _join(base: str, path: str) -> str:
    return base.rstrip("/") + "/" + path.lstrip("/")


def _headers(provider: Provider, key: str | None) -> dict[str, str]:
    headers = {"content-type": "application/json"}
    if key:
        if provider.wire == "anthropic":
            headers["x-api-key"] = key
            headers["anthropic-version"] = "2023-06-01"
        elif provider.wire == "google":
            pass  # key travels in the query string
        elif provider.wire == "ollama":
            headers["authorization"] = f"Bearer {key}"
        else:
            headers["authorization"] = f"Bearer {key}"
    return headers


def _discovery_url(provider: Provider, key: str | None) -> tuple[str, dict[str, str]]:
    headers = _headers(provider, key)
    if provider.wire == "ollama":
        return _join(provider.base_url, "api/tags"), headers
    if provider.wire == "google":
        suffix = f"models?key={key}" if key else "models"
        return _join(provider.base_url, suffix), headers
    return _join(provider.base_url, "models"), headers


def _parse_models(provider: Provider, body: Any) -> list[str]:
    models: list[str] = []
    if isinstance(body, dict):
        data = body.get("data") or body.get("models") or body.get("ollama")
        if isinstance(data, list):
            for item in data:
                name = item.get("id") or item.get("name") or item.get("model") if isinstance(item, dict) else None
                if isinstance(name, str) and name:
                    models.append(name)
    return sorted(dict.fromkeys(models))


def _chat_request(provider: Provider, model: str, key: str | None, prompt: str,
                  max_tokens: int) -> tuple[str, dict[str, str], dict[str, Any]]:
    headers = _headers(provider, key)
    messages = [{"role": "user", "content": prompt}]
    if provider.wire == "anthropic":
        payload = {"model": model, "max_tokens": max_tokens, "messages": messages}
        return _join(provider.base_url, "messages"), headers, payload
    if provider.wire == "google":
        url = _join(provider.base_url, f"models/{model}:generateContent")
        if key:
            url += f"?key={key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_tokens},
        }
        return url, headers, payload
    if provider.wire == "ollama":
        payload = {"model": model, "messages": messages, "stream": False}
        return _join(provider.base_url, "api/chat"), headers, payload
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens}
    return _join(provider.base_url, "chat/completions"), headers, payload


def _parse_answer(provider: Provider, body: Any) -> tuple[str, dict[str, int]]:
    if not isinstance(body, dict):
        return str(body), {}
    tokens: dict[str, int] = {}
    usage = body.get("usage") or body.get("usageMetadata") or {}
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens", usage.get("promptTokenCount")))
        completion = usage.get("completion_tokens", usage.get("output_tokens", usage.get("candidatesTokenCount")))
        if isinstance(prompt_tokens, int):
            tokens["prompt"] = prompt_tokens
        if isinstance(completion, int):
            tokens["completion"] = completion
    if provider.wire == "anthropic":
        blocks = body.get("content") or []
        text = "".join(block.get("text", "") for block in blocks if isinstance(block, dict))
        return text, tokens
    if provider.wire == "google":
        candidates = body.get("candidates") or []
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            return "".join(part.get("text", "") for part in parts if isinstance(part, dict)), tokens
        return "", tokens
    if provider.wire == "ollama":
        message = body.get("message") or {}
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            tokens.setdefault("prompt", int(body.get("prompt_eval_count", 0)))
            tokens.setdefault("completion", int(body.get("eval_count", 0)))
            return str(message["content"]), tokens
        return str(body.get("response", "")), tokens
    choices = body.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        return str(message.get("content", "")), tokens
    return "", tokens


def offline_answer(prompt: str, context: str | None = None, limit: int = 800) -> str:
    basis = context or prompt
    lines = [line.strip() for line in basis.splitlines() if line.strip()][:3]
    summary = " ".join(lines)[:limit]
    return f"[offline deterministic] {summary}" if summary else "[offline deterministic] no input"


# ------------------------------------------------------------------- gateway

@dataclass
class ChainItem:
    provider: str
    model: str


def parse_chain(chain: str) -> list[ChainItem]:
    items: list[ChainItem] = []
    for raw in chain.split(","):
        raw = raw.strip()
        if not raw:
            continue
        provider, _, model = raw.partition(":")
        if not model:
            provider_obj = BY_ID.get(provider)
            if provider_obj is None or not provider_obj.models:
                raise GatewayError(f"chain item '{raw}' needs provider:model")
            model = provider_obj.models[0]
        if provider not in BY_ID:
            raise GatewayError(f"unknown provider '{provider}' in chain")
        items.append(ChainItem(provider, model))
    if not items:
        raise GatewayError("empty provider chain")
    return items


class LLMGateway:
    def __init__(self, vault: KeyVault, ledger: UsageLedger,
                 transport: Transport | None = None,
                 sleep: Callable[[float], None] | None = None,
                 clock: Callable[[], float] | None = None,
                 rng: random.Random | None = None,
                 retries: int = 2, breaker_threshold: int = 3,
                 breaker_cooldown: float = 30.0) -> None:
        self.vault = vault
        self.ledger = ledger
        self.transport = transport or urllib_transport
        self.sleep = sleep or time.sleep
        self.clock = clock or time.monotonic
        self.rng = rng or random.Random()
        self.retries = retries
        self.breaker = CircuitBreaker(breaker_threshold, breaker_cooldown, self.clock)

    def providers(self, kind: str | None = None) -> list[Provider]:
        return [p for p in CATALOG if kind is None or p.kind == kind]

    def discover_models(self, provider_id: str, refresh: bool = True,
                        timeout: float = 8.0) -> Discovery:
        provider = BY_ID.get(provider_id)
        if provider is None:
            raise GatewayError(f"unknown provider '{provider_id}'")
        curated = list(provider.models)
        if not refresh:
            return Discovery(provider_id, curated, "curated")
        key = self.vault.get(provider_id) if provider.kind != "local" else None
        url, headers = _discovery_url(provider, key)
        status, body = self.transport("GET", url, headers, None, timeout)
        if status == 200:
            models = _parse_models(provider, body)
            if models:
                return Discovery(provider_id, models, "live")
        return Discovery(provider_id, curated, "curated", f"HTTP {status}")

    def _attempt(self, provider: Provider, model: str, key: str | None, prompt: str,
                 max_tokens: int, timeout: float) -> tuple[int, Any, list[float]]:
        url, headers, payload = _chat_request(provider, model, key, prompt, max_tokens)
        delays: list[float] = []
        status: int = 0
        body: Any = {}
        for attempt in range(self.retries + 1):
            status, body = self.transport("POST", url, headers, payload, timeout)
            if status != 429 and status < 500:
                break
            if attempt < self.retries:
                base = float(min(8, 2 ** attempt))
                delay = base * (0.5 + self.rng.random())
                delays.append(delay)
                self.sleep(delay)
        return status, body, delays

    def ask(self, prompt: str, chain: str | None = None, max_tokens: int = 512,
            offline: bool = False, context: str | None = None,
            timeout: float = 60.0) -> Answer:
        if not prompt.strip() and not context:
            raise GatewayError("prompt is empty")
        full_prompt = prompt
        if context:
            full_prompt = f"{prompt}\n\nContext:\n{context[:MAX_PROMPT_CHARS]}"
        if offline:
            answer = Answer(offline_answer(prompt, context), "offline", "deterministic",
                            "offline-deterministic")
            self.ledger.record({"provider": "offline", "model": "deterministic",
                                "status": "offline", "mode": "offline-deterministic"})
            return answer
        items = parse_chain(chain or os.environ.get("LLM_CHAIN", DEFAULT_CHAIN))
        attempts: list[dict[str, Any]] = []
        for item in items:
            provider = BY_ID[item.provider]
            if not self.breaker.allow(provider.id):
                attempts.append({"provider": provider.id, "model": item.model,
                                 "status": "circuit-open"})
                self.ledger.record({"provider": provider.id, "model": item.model,
                                    "status": "circuit-open", "mode": "live"})
                continue
            key = None if provider.kind == "local" else self.vault.get(provider.id)
            if provider.kind != "local" and not key and provider.env:
                attempts.append({"provider": provider.id, "model": item.model,
                                 "status": "no-key", "error": f"set {provider.env}"})
                self.ledger.record({"provider": provider.id, "model": item.model,
                                    "status": "no-key", "mode": "live"})
                self.breaker.failure(provider.id)
                continue
            started = time.perf_counter()
            try:
                status, body, delays = self._attempt(provider, item.model, key, full_prompt,
                                                     max_tokens, timeout)
            except Exception as exc:  # noqa: BLE001 - transport bugs must not kill the chain
                status, body, delays = 0, {"error": str(exc)}, []
            latency = (time.perf_counter() - started) * 1000
            if status == 200:
                text, tokens = _parse_answer(provider, body)
                if text.strip():
                    self.breaker.success(provider.id)
                    attempts.append({"provider": provider.id, "model": item.model,
                                     "status": "ok", "latency_ms": round(latency, 2),
                                     "retries_slept": [round(d, 3) for d in delays]})
                    self.ledger.record({"provider": provider.id, "model": item.model,
                                        "status": "ok", "mode": "live", "latency_ms": round(latency, 2),
                                        "prompt_tokens": tokens.get("prompt"),
                                        "completion_tokens": tokens.get("completion")})
                    return Answer(text, provider.id, item.model, "live", attempts, tokens, latency)
                error = "empty completion"
            else:
                error = f"HTTP {status}"
            self.breaker.failure(provider.id)
            snippet = json.dumps(body)[:200] if not isinstance(body, str) else body[:200]
            attempts.append({"provider": provider.id, "model": item.model,
                             "status": "error", "error": error,
                             "detail": snippet, "retries_slept": [round(d, 3) for d in delays]})
            self.ledger.record({"provider": provider.id, "model": item.model,
                                "status": "error", "mode": "live",
                                "error": error, "latency_ms": round(latency, 2)})
        if context is not None or os.environ.get("LLM_OFFLINE"):
            answer = Answer(offline_answer(prompt, context), "offline", "deterministic",
                            "offline-deterministic", attempts)
            self.ledger.record({"provider": "offline", "model": "deterministic",
                                "status": "offline", "mode": "offline-deterministic"})
            return answer
        raise GatewayError(f"no provider answered: {json.dumps(attempts, ensure_ascii=False)}")


# ----------------------------------------------------------------------- CLI

def _default_vault_path() -> Path:
    env = os.environ.get("LLM_VAULT_PATH")
    if env:
        return Path(env)
    return Path.home() / f".{APP_NAME}" / "llm-vault.json"


def _default_ledger_path(vault_path: Path) -> Path:
    env = os.environ.get("LLM_LEDGER_PATH")
    return Path(env) if env else vault_path.with_name("llm-usage.jsonl")


def register_cli(subparsers: argparse._SubParsersAction[Any]) -> None:
    llm = subparsers.add_parser(
        "llm", help="BYOK LLM gateway: 64+ providers, encrypted keys, fallback chains")
    llm.add_argument("--vault", default=None, help=f"vault path (default: ~/.{APP_NAME}/llm-vault.json)")
    actions = llm.add_subparsers(dest="llm_command", required=True)

    providers = actions.add_parser("providers", help="list catalog providers")
    providers.add_argument("--kind", choices=["free", "cloud", "local", "custom"])
    providers.add_argument("--json", action="store_true")
    providers.set_defaults(func=run_cli)

    models = actions.add_parser("models", help="discover models live, fall back to curated")
    models.add_argument("provider")
    models.add_argument("--offline", action="store_true", help="skip the live call, show curated")
    models.add_argument("--json", action="store_true")
    models.set_defaults(func=run_cli)

    vault = actions.add_parser("vault", help="manage encrypted provider keys")
    vault_actions = vault.add_subparsers(dest="vault_command", required=True)
    vset = vault_actions.add_parser("set")
    vset.add_argument("provider")
    vset.add_argument("--key-env", default=None, help="read the key from this environment variable")
    vset.add_argument("--json", action="store_true")
    vset.set_defaults(func=run_cli)
    vlist = vault_actions.add_parser("list")
    vlist.add_argument("--json", action="store_true")
    vlist.set_defaults(func=run_cli)
    vremove = vault_actions.add_parser("remove")
    vremove.add_argument("provider")
    vremove.add_argument("--json", action="store_true")
    vremove.set_defaults(func=run_cli)

    ask = actions.add_parser("ask", help="ask a provider chain; real inference or explicit offline")
    ask.add_argument("prompt", nargs="*", help="prompt text")
    ask.add_argument("--chain", default=None, help="provider:model,provider:model")
    ask.add_argument("--file", default=None, help="append a file as context")
    ask.add_argument("--max-tokens", type=int, default=512)
    ask.add_argument("--offline", action="store_true", help="deterministic offline answer")
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(func=run_cli)

    usage = actions.add_parser("usage", help="show the usage ledger")
    usage.add_argument("--limit", type=int, default=20)
    usage.add_argument("--json", action="store_true")
    usage.set_defaults(func=run_cli)


def _vault_for(args: argparse.Namespace) -> KeyVault:
    return KeyVault(args.vault or _default_vault_path())


def run_cli(args: argparse.Namespace) -> int:
    vault_path = Path(args.vault) if getattr(args, "vault", None) else _default_vault_path()
    command = getattr(args, "llm_command", None)
    if command == "providers":
        selected = [p for p in CATALOG if getattr(args, "kind", None) in (None, p.kind)]
        rows = [{"id": p.id, "label": p.label, "kind": p.kind, "wire": p.wire,
                 "env": p.env, "models": list(p.models), "note": p.note}
                for p in selected]
        if args.json:
            print(json.dumps({"count": len(rows), "providers": rows}, indent=2))
        else:
            for provider in selected:
                suffix = f"  [{provider.env}]" if provider.env else ""
                print(f"{provider.id:<16} {provider.kind:<7} {provider.label}{suffix}")
            print(f"\n{len(rows)} providers. {len(CATALOG)} in catalog.")
        return 0
    if command == "models":
        gateway = LLMGateway(_vault_for(args), UsageLedger(_default_ledger_path(vault_path)))
        result = gateway.discover_models(args.provider, refresh=not args.offline)
        if args.json:
            print(json.dumps({"provider": result.provider, "source": result.source,
                              "models": result.models, "error": result.error}, indent=2))
        else:
            print(f"{result.provider}: {len(result.models)} models ({result.source}"
                  f"{', ' + result.error if result.error else ''})")
            for model in result.models:
                print(f"  {model}")
        return 0 if result.models else 1
    if command == "vault":
        vault = _vault_for(args)
        sub = args.vault_command
        if sub == "set":
            key = os.environ.get(args.key_env) if args.key_env else None
            if not key:
                key = getpass.getpass(f"paste key for {args.provider}: ").strip()
            vault.set(args.provider, key)
            if args.json:
                print(json.dumps({"provider": args.provider, "stored": True,
                                  "fingerprint": key[-4:].rjust(len(key), "*")[-8:]}))
            else:
                print(f"stored {args.provider} key (AES-256-GCM, fingerprint ****{key[-4:]})")
            return 0
        if sub == "list":
            ids = vault.providers()
            if args.json:
                print(json.dumps({"providers": ids}, indent=2))
            else:
                print("\n".join(ids) if ids else "vault is empty")
            return 0
        if sub == "remove":
            removed = vault.remove(args.provider)
            print(json.dumps({"removed": removed}) if args.json
                  else ("removed" if removed else "no such provider"))
            return 0 if removed else 1
    if command == "ask":
        prompt = " ".join(args.prompt).strip()
        context = None
        if args.file:
            context = Path(args.file).read_text(encoding="utf-8")
        gateway = LLMGateway(_vault_for(args), UsageLedger(_default_ledger_path(vault_path)))
        answer = gateway.ask(prompt, chain=args.chain, max_tokens=args.max_tokens,
                             offline=args.offline, context=context)
        if args.json:
            print(json.dumps(answer.as_dict(), indent=2, ensure_ascii=False))
        else:
            print(answer.text)
            print(f"\n[{answer.mode} | {answer.provider}:{answer.model}]", file=sys.stderr)
        return 0
    if command == "usage":
        rows = UsageLedger(_default_ledger_path(vault_path)).tail(args.limit)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for row in rows:
                print(f"{row.get('ts', '?')} {row.get('provider', '?'):<14}"
                      f"{row.get('model', '?'):<22} {row.get('status', '?'):<12}"
                      f"{row.get('latency_ms', '')}")
        return 0
    return 2
