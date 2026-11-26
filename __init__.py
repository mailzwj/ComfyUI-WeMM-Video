import os

import folder_paths

_LLM_FOLDER = os.path.join(folder_paths.models_dir, "LLM")
try:
    _llm_paths = folder_paths.get_folder_paths("LLM")
except KeyError:
    _llm_paths = []
if _LLM_FOLDER not in _llm_paths:
    folder_paths.add_model_folder_path("LLM", _LLM_FOLDER)

from .nodes import comfy_entrypoint  # noqa: E402

__all__ = ["comfy_entrypoint"]
