# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The actions server's routes and `create_app`, which builds an app only when called."""

import logging
from pathlib import Path
from typing import Dict, Optional, Sequence

from fastapi import APIRouter, FastAPI, Request
from pydantic import BaseModel, Field

from nemoguardrails.actions.action_dispatcher import ActionDispatcher

log = logging.getLogger(__name__)

api_description = """Guardrails Action Sever API."""

router = APIRouter()


class RequestBody(BaseModel):
    """Request body for executing an action."""

    action_name: str = ""
    action_parameters: Dict = Field(default={}, description="The list of action parameters.")


class ResponseBody(BaseModel):
    """Response body for action execution."""

    status: str = "success"  # success / failed
    result: Optional[str]


@router.post(
    "/v1/actions/run",
    summary="Execute action",
    response_model=ResponseBody,
)
async def run_action(body: RequestBody, request: Request):
    """Execute the specified action and return the result.

    Args:
        body (RequestBody): The request body containing action_name and action_parameters.

    Returns:
        dict: The response containing the execution status and result.
    """

    log.info(f"Request body: {body}")
    result, status = await request.app.action_dispatcher.execute_action(body.action_name, body.action_parameters)
    resp = {"status": status, "result": result}
    log.info(f"Response: {resp}")
    return resp


@router.get(
    "/v1/actions/list",
    summary="List available actions",
)
async def get_actions_list(request: Request):
    """Returns the list of available actions."""

    return request.app.action_dispatcher.get_registered_actions()


def create_app(actions_paths: Sequence[Path] = ()) -> FastAPI:
    """Build the server for the library's actions and those in *actions_paths*, never the working directory's."""
    app = FastAPI(
        title="Guardrails Action Server API",
        description=api_description,
        version="0.1.0",
        license_info={"name": "Apache License, Version 2.0"},
    )
    app.action_dispatcher = ActionDispatcher(load_all_actions=True, load_cwd_actions=False)
    # Not `import_paths`, which strips whitespace and so could load a different directory than the one named.
    for path in actions_paths:
        app.action_dispatcher.load_actions_from_path(Path(path))
    app.include_router(router)
    return app
