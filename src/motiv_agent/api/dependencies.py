"""Shared FastAPI runtime and service dependency helpers."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request

from motiv_agent.bootstrap import AppRuntime
from motiv_agent.services.admin_service import AdminService
from motiv_agent.services.chat_service import ChatService


def get_runtime(request: Request) -> AppRuntime:
    """FastAPI dependency verifying AppRuntime was initialized in lifespan."""
    runtime = getattr(request.app.state, "runtime", None)
    if not isinstance(runtime, AppRuntime):
        raise HTTPException(status_code=503, detail="Runtime is not initialized.")
    return runtime


RuntimeDep = Annotated[AppRuntime, Depends(get_runtime)]


def get_chat_service(runtime: RuntimeDep) -> ChatService:
    """FastAPI dependency returning ChatService from lifespan AppRuntime."""
    return runtime.chat_service


def get_admin_service(runtime: RuntimeDep) -> AdminService:
    """FastAPI dependency returning AdminService from lifespan AppRuntime."""
    return runtime.admin_service


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
AdminServiceDep = Annotated[AdminService, Depends(get_admin_service)]
