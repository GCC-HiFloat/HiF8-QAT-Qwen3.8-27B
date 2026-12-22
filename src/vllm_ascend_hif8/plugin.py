"""vLLM general-plugin entry point."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

_registered = False
_QUANT_TYPE = "W8A8HIF8_SOFT"
_STATIC_QUANT_TYPE = "W8A8HIF8_STATIC"
_HIF8_KV_CACHE_ENV = "HIF8_KV_CACHE"
_HIF8_METADATA_FILENAME = "hif8_metadata.json"
_HIF8_SLIDING_WINDOW_ENV = "HIF8_ALLOW_SLIDING_WINDOW"
_ENGINE_CORE_WRAPPER_MARKER = "_hif8_static_kv_engine_core_wrapper"
_ADAPT_PATCH_WRAPPER_MARKER = "_hif8_static_kv_adapt_patch_wrapper"
_original_engine_core_run: Any = None
_original_adapt_patch: Any = None
_SPARK_MAPPING_MARKER = "_hif8_spark_mapping_installed"
_SPARK_COLUMN_MARKER = "_hif8_spark_column_linear"
# vLLM configures the ``vllm`` logger (and disables propagation from it), so
# use that namespace rather than the package logger to make the child-process
# activation message visible in ordinary vLLM logs.
_logger = logging.getLogger("vllm")


def _checkpoint_path_from_config(vllm_config: Any) -> Path | None:
    """Resolve a local model directory from a serialized VllmConfig.

    The V1 EngineCore is launched with ``spawn``. The child receives the
    complete config object, but selected environment variables are not
    reliably inherited by the CANN/vLLM process launcher. The model path is
    therefore the stable source of truth for deciding whether a static HiF8
    checkpoint is in use.

    Remote object-store URIs and model IDs are intentionally ignored here;
    they are resolved by vLLM before the worker-side runtime needs the
    metadata. In that case the caller can still use the explicit
    ``HIF8_KV_CACHE=1`` opt-in.
    """
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return None
    for attribute in ("model_weights", "model"):
        value = getattr(model_config, attribute, None)
        if not value or not isinstance(value, (str, os.PathLike)):
            continue
        try:
            candidate = Path(value).expanduser()
        except (TypeError, ValueError, OSError):
            continue
        if candidate.is_dir():
            return candidate
    return None


def _is_static_hif8_checkpoint(checkpoint: Path) -> bool:
    """Return whether ``checkpoint`` declares static W8A8KV8 metadata.

    A static declaration is enough to enable the adapter. Detailed metadata
    validation remains in ``kv_runtime._load_static_kv_scale_values``; keeping
    that validation in one place makes malformed static checkpoints fail
    closed instead of silently switching to dynamic KV quantization.
    """
    metadata_path = checkpoint / _HIF8_METADATA_FILENAME
    if not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "cannot inspect HiFloat8 checkpoint metadata in "
            f"{metadata_path}"
        ) from error
    return isinstance(metadata, dict) and metadata.get("format") == _STATIC_QUANT_TYPE


def _allow_spark_sliding_window(vllm_config: Any) -> None:
    """Enable local-attention pages for an explicitly opted-in Spark run."""
    checkpoint = _checkpoint_path_from_config(vllm_config)
    if checkpoint is None:
        return
    metadata_path = checkpoint / _HIF8_METADATA_FILENAME
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, TypeError, json.JSONDecodeError):
        return
    if isinstance(metadata, dict) and metadata.get("model_type") in {"spark2_5", "gemma4", "gemma4_text", "gpt_oss"}:
        os.environ[_HIF8_SLIDING_WINDOW_ENV] = "1"


def _enable_static_kv_from_config(vllm_config: Any) -> bool:
    """Enable static KV in an EngineCore process from checkpoint metadata."""
    # Explicitly allow an evaluation run to keep BF16 KV while retaining the
    # static HiF8 weight/activation path. This is useful for attributing
    # accuracy deltas; normal production runs leave the flag unset and use the
    # checkpoint-declared W8A8KV8 cache.
    if os.environ.get("HIF8_DISABLE_KV_CACHE") == "1":
        return False
    if os.environ.get(_HIF8_KV_CACHE_ENV) == "1":
        return True
    checkpoint = _checkpoint_path_from_config(vllm_config)
    if checkpoint is not None:
        _allow_spark_sliding_window(vllm_config)
    if checkpoint is None or not _is_static_hif8_checkpoint(checkpoint):
        return False
    os.environ[_HIF8_KV_CACHE_ENV] = "1"
    _logger.info(
        "HIF8 EngineCore enabled static KV from checkpoint metadata "
        "(pid=%d, checkpoint=%s)",
        os.getpid(),
        checkpoint,
    )
    return True


def _hif8_engine_core_run(*args: Any, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs: Any):
    """Spawn-safe V1 EngineCore entry point.

    ``multiprocessing`` serializes this module-level function by name. In a
    fresh child interpreter the class still points at upstream's entry point,
    while in the parent it points at this wrapper; handling both cases keeps
    the wrapper compatible with other vLLM-Ascend patches that may wrap the
    same entry point.
    """
    try:
        from vllm.v1.engine.core import EngineCoreProc
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "HIF8 EngineCore wrapper was invoked without vLLM V1 available"
        ) from error

    current = EngineCoreProc.run_engine_core
    if current is _hif8_engine_core_run:
        current = _original_engine_core_run
    if current is None:
        raise RuntimeError("HIF8 EngineCore wrapper has no upstream entry point")
    vllm_config = kwargs.get("vllm_config")
    if os.environ.get(_HIF8_KV_CACHE_ENV) == "1":
        _allow_spark_sliding_window(vllm_config)
    _enable_static_kv_from_config(vllm_config)
    return current(*args, dp_rank=dp_rank, local_dp_rank=local_dp_rank, **kwargs)


def _install_engine_core_static_kv_wrapper() -> None:
    """Wrap the V1 spawn entry point exactly once per interpreter."""
    global _original_engine_core_run
    try:
        from vllm.v1.engine.core import EngineCoreProc
    except Exception:
        # The general plugin is also discoverable by vLLM V0 and by small
        # tooling processes that do not import the V1 engine package. Those
        # processes have no EngineCore spawn boundary to patch. A broad
        # catch is intentional: plugin discovery can run while a test/tool
        # has installed partial ``vllm``/``torch`` stubs in sys.modules.
        return

    current = EngineCoreProc.run_engine_core
    if getattr(current, _ENGINE_CORE_WRAPPER_MARKER, False):
        return
    _original_engine_core_run = current
    setattr(_hif8_engine_core_run, _ENGINE_CORE_WRAPPER_MARKER, True)
    EngineCoreProc.run_engine_core = staticmethod(_hif8_engine_core_run)


def _install_adapt_patch_hook() -> None:
    """Re-apply the EngineCore wrapper after vLLM-Ascend global patches.

    Ascend's platform setup currently replaces ``run_engine_core`` from its
    balance-scheduling patch. General-plugin registration can happen before
    that setup, so wrapping only the class method once is insufficient. This
    small hook runs after every ``adapt_patch`` call and composes with any
    existing wrapper (including the KV runtime's deferred hook).
    """
    global _original_adapt_patch
    try:
        import vllm_ascend.utils as ascend_utils
    except Exception:
        return

    current = ascend_utils.adapt_patch
    if getattr(current, _ADAPT_PATCH_WRAPPER_MARKER, False):
        return
    _original_adapt_patch = current

    def adapt_patch(is_global_patch: bool = False, *args: Any, **kwargs: Any):
        result = current(is_global_patch=is_global_patch, *args, **kwargs)
        _install_engine_core_static_kv_wrapper()
        return result

    setattr(adapt_patch, _ADAPT_PATCH_WRAPPER_MARKER, True)
    ascend_utils.adapt_patch = adapt_patch


def _install_embedding_adapter() -> None:
    """Teach vllm-ascend's wrapper to delegate embedding to its scheme.

    vLLM checks for a class-level ``embedding`` override while constructing a
    VocabParallelEmbedding. AscendEmbeddingMethod currently only inherits the
    linear wrapper, even when the selected scheme supports embedding.
    """
    from vllm_ascend.quantization.method_adapters import AscendEmbeddingMethod

    if "embedding" in AscendEmbeddingMethod.__dict__:
        return

    def embedding(self, layer, input_ids):
        method = getattr(self.quant_method, "embedding", None)
        if method is None:
            raise NotImplementedError(
                f"{type(self.quant_method).__name__} does not implement quantized embedding"
            )
        return method(layer, input_ids)

    AscendEmbeddingMethod.embedding = embedding


def _install_qwen35_embedding_constructor_adapter() -> None:
    """Supply missing embedding metadata and tied-weight aliases.

    Transformers' tied language-model head is exposed to vLLM as
    ``lm_head.weight`` even when the checkpoint stores only
    ``model.embedding.weight``. The modelslim quantizer looks up the former
    name while constructing ``ParallelLMHead``. Add the alias to the
    in-memory description for Spark; no tensor or metadata entry is added to
    the exported checkpoint.
    """
    import inspect

    from vllm_ascend.ops.vocab_parallel_embedding import AscendVocabParallelEmbedding

    original_init = AscendVocabParallelEmbedding.__init__
    if getattr(original_init, "_hif8_qwen35_adapter", False):
        return

    def init(self, *args, **kwargs):
        from vllm.config import get_current_vllm_config

        bound = inspect.signature(original_init).bind_partial(self, *args, **kwargs)
        quant_config_missing = "quant_config" not in bound.arguments
        prefix_missing = "prefix" not in bound.arguments
        candidate = bound.arguments.get("quant_config")
        if candidate is None:
            try:
                candidate = get_current_vllm_config().quant_config
            except Exception:
                candidate = None
        if candidate is not None:
            description = getattr(candidate, "quant_description", None)
            if isinstance(description, dict) and description.get("model.embedding.weight"):
                description.setdefault("lm_head.weight", description["model.embedding.weight"])
                # Transformers' generic wrapper constructs the base embedding
                # with an empty prefix. Spark stores this weight under
                # ``model.embedding``; pass the checkpoint prefix explicitly
                # so modelslim selects the HiFloat8 embedding scheme.
                if (
                    getattr(get_current_vllm_config().model_config.hf_config, "model_type", None)
                    == "spark2_5"
                    and not bound.arguments.get("prefix", "")
                ):
                    kwargs["prefix"] = "model.embedding"
                    bound = inspect.signature(original_init).bind_partial(self, *args, **kwargs)
                    prefix_missing = False
        if quant_config_missing and prefix_missing:
            vllm_config = get_current_vllm_config()
            model_type = vllm_config.model_config.hf_config.model_type
            candidate = vllm_config.quant_config
            description = getattr(candidate, "quant_description", {})
            for weight_name in (
                "language_model.model.embed_tokens.weight",
                "model.embed_tokens.weight",
            ):
                if model_type in {"qwen3_5", "qwen3_5_moe"} and description.get(weight_name) == _QUANT_TYPE:
                    kwargs["quant_config"] = candidate
                    kwargs["prefix"] = weight_name[: -len(".weight")]
                    break
        original_init(self, *args, **kwargs)
        if os.environ.get("HIF8_DEBUG_EMBEDDING") == "1":
            _logger.warning(
                "HIF8 embedding init prefix=%s quant_method=%s params=%s description_keys=%s",
                bound.arguments.get("prefix", kwargs.get("prefix", "")),
                type(getattr(self, "quant_method", None)).__name__,
                tuple(name for name, _ in self.named_parameters()),
                tuple(sorted(getattr(candidate, "quant_description", {}).keys()))[:8],
            )

    init._hif8_qwen35_adapter = True
    AscendVocabParallelEmbedding.__init__ = init


def register() -> None:
    """Import the scheme once in every vLLM process.

    Native operators are loaded lazily when the registered scheme is selected.
    This lets non-HiFloat8 vLLM invocations coexist with the installed package,
    while a HiFloat8 checkpoint still fails explicitly if its native OPP is not
    installed.
    """
    global _registered
    # Keep this outside the registration guard. A tooling process may load
    # the general plugin before importing the V1 engine; if that engine is
    # imported later in the same interpreter we still need to patch its spawn
    # entry point.
    _install_engine_core_static_kv_wrapper()
    _install_adapt_patch_hook()
    if _registered:
        return

    from .runtime import configure_opp_path

    configure_opp_path(required=False)
    # V1 starts EngineCore with multiprocessing ``spawn``. Install this
    # before the process manager captures its target so a static checkpoint can
    # re-enable the KV adapter inside the child even when HIF8_KV_CACHE was
    # dropped by the launcher.
    if __import__("os").environ.get("HIF8_KV_CACHE") == "1":
        from .kv_runtime import install_hif8_kv_cache_adapter

        install_hif8_kv_cache_adapter()
        _logger.info(
            "Installed HiFloat8 KV-cache adapter (pid=%d)",
            os.getpid(),
        )
    # Register fake tensor implementations for torch.compile in each process.
    try:
        from . import fake_tensors
        fake_tensors.register_fake_tensor_impls()
    except Exception:
        pass  # Eager execution remains available without fake tensor registration.
    from . import scheme  # noqa: F401
    _install_embedding_adapter()
    _install_qwen35_embedding_constructor_adapter()

    _registered = True
