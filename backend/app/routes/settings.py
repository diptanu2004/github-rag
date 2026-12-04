"""What the frontend needs to set itself up, and a way to test a visitor's key."""
from contextlib import nullcontext

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from ..services.deployment import llm_settings, public_config, rate_limit
from ..services.llm_factory import classify_llm_error, current_settings, get_llm, use_llm_settings

router = APIRouter()


@router.get("/config")
def config():
    return public_config()


@router.post("/llm/check")
def check_key(request: Request):
    """One tiny request with the key from the BYOK headers (or the server's
    config when there are none), so a visitor finds out right away whether it
    works. The key is used for this call only and never stored."""
    rate_limit("llm_check", request, limit=10, window_s=60)
    byok = llm_settings(request)
    with use_llm_settings(byok) if byok else nullcontext():
        settings = current_settings()
        if settings.provider != "colab" and not settings.api_key:
            status, message = classify_llm_error(RuntimeError("no key"), settings)
            return JSONResponse(status_code=status, content={"ok": False, "error": message})
        try:
            get_llm(colab_max_tokens=8).invoke("Reply with the single word OK.")
        except Exception as e:
            status, message = classify_llm_error(e, settings)
            return JSONResponse(status_code=status, content={"ok": False, "error": message})
    return {"ok": True, "provider": settings.provider, "model": settings.model}
