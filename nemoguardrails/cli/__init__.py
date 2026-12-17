# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


import logging
import os
from enum import Enum
from pathlib import Path
from typing import List, Literal, Optional

import typer
import yaml
from pydantic import ValidationError

from nemoguardrails import RailsConfig, __version__
from nemoguardrails.cli.chat import run_chat
from nemoguardrails.cli.migration import migrate
from nemoguardrails.cli.providers import _list_providers, select_provider_with_type
from nemoguardrails.eval import cli as eval_cli
from nemoguardrails.logging.verbose import set_verbose
from nemoguardrails.utils import init_random_seed


class ColangVersions(str, Enum):
    one = "1.0"
    two_alpha = "2.0-alpha"


_COLANG_VERSIONS = [version.value for version in ColangVersions]


app = typer.Typer()

app.add_typer(eval_cli.app, name="eval", short_help="Evaluation a guardrail configuration.")
app.pretty_exceptions_enable = False

logging.getLogger().setLevel(logging.WARNING)


@app.command()
def chat(
    config: List[str] = typer.Option(
        default=["config"],
        exists=True,
        help="Path to a directory containing configuration files to use. "
        "Can also point to a single configuration file.",
    ),
    verbose: bool = typer.Option(
        default=False,
        help="If the chat should be verbose and output detailed logging information.",
    ),
    verbose_no_llm: bool = typer.Option(
        default=False,
        help="If the chat should be verbose and exclude the prompts and responses for the LLM calls.",
    ),
    verbose_simplify: bool = typer.Option(
        default=False,
        help="Simplify further the verbose output.",
    ),
    debug_level: List[str] = typer.Option(
        default=[],
        help="Enable debug mode which prints rich information about the flows execution. "
        "Available levels: WARNING, INFO, DEBUG",
    ),
    streaming: bool = typer.Option(
        default=False,
        help="If the chat should use the streaming mode, if possible.",
    ),
    server_url: Optional[str] = typer.Option(
        default=None,
        help="If specified, the chat CLI will interact with a server, rather than load the config. "
        "In this case, the --config-id must also be specified.",
    ),
    config_id: Optional[str] = typer.Option(
        default=None, help="The config_id to be used when interacting with the server."
    ),
):
    """Start an interactive chat session."""
    if len(config) > 1:
        typer.secho("Multiple configurations are not supported.", fg=typer.colors.RED)
        typer.echo("Please provide a single folder.")
        raise typer.Exit(1)

    # We enable verbose mode automatically when a debug level is specified.
    # If the `--verbose-no-llm` mode is used, we activate the verbose mode as well.
    # This means that the user doesn't have to use both options at the same time.
    verbose = verbose or verbose_no_llm or len(debug_level) > 0

    if len(debug_level) > 0 or os.environ.get("DEBUG_MODE"):
        init_random_seed(0)

    if verbose:
        set_verbose(
            True,
            llm_calls=not verbose_no_llm,
            debug=len(debug_level) > 0,
            debug_level=debug_level[0] if debug_level else "INFO",
            simplify=verbose_simplify,
        )

    # Claim the deployment context before LLMRails is constructed in
    # run_chat. The subsequent report_usage call inside LLMRails.__init__
    # will read this override and emit with deploymentType="cli".
    from nemoguardrails.telemetry import DeploymentTypeEnum, set_deployment_type

    set_deployment_type(DeploymentTypeEnum.CLI.value)

    run_chat(
        config_path=config[0],
        verbose=verbose,
        verbose_llm_calls=not verbose_no_llm,
        streaming=streaming,
        server_url=server_url,
        config_id=config_id,
    )


_METRICS_EXPORTER_HELP = (
    "Expose the IORails non-streaming admission-queue metrics (guardrails.nonstream.*) on a scrape "
    "endpoint. Supported: 'prometheus'. Overrides NEMO_GUARDRAILS_SERVER_METRICS_EXPORTER; "
    "metrics are not exported by default."
)


@app.command()
def server(
    port: int = typer.Option(default=8000, help="The port that the server should listen on. "),
    config: List[str] = typer.Option(
        default=[],
        exists=True,
        help="Path to a directory containing multiple configuration sub-folders.",
    ),
    default_config_id: Optional[str] = typer.Option(
        default=None,
        help="The default configuration to use when no config is specified.",
    ),
    verbose: bool = typer.Option(
        default=False,
        help="If the server should be verbose and output detailed logs including prompts.",
    ),
    disable_chat_ui: bool = typer.Option(
        default=False,
        help="Weather the ChatUI should be disabled",
    ),
    auto_reload: bool = typer.Option(default=False, help="Enable auto reload option."),
    prefix: str = typer.Option(
        default="",
        help="A prefix that should be added to all server paths. Should start with '/'.",
    ),
    metrics_exporter: Optional[str] = typer.Option(default=None, help=_METRICS_EXPORTER_HELP),
    metrics_host: Optional[str] = typer.Option(
        default=None,
        help="Interface for the Prometheus scrape endpoint. Overrides NEMO_GUARDRAILS_SERVER_METRICS_HOST (default 0.0.0.0).",
    ),
    metrics_port: Optional[int] = typer.Option(
        default=None,
        help="Port for the Prometheus scrape endpoint. Overrides NEMO_GUARDRAILS_SERVER_METRICS_PORT (default 9464).",
    ),
):
    """Start a NeMo Guardrails server."""

    # Forward the disable-chat-ui flag via env var so api.py can read it at
    # module-load time, before the chainlit mount happens.
    if disable_chat_ui:
        os.environ["NEMO_GUARDRAILS_DISABLE_CHAT_UI"] = "true"

    # The metrics flags are forwarded the same way so the server lifespan, which
    # also runs under a bare uvicorn invocation, sees one source of truth.
    _forward_metrics_options(metrics_exporter, metrics_host, metrics_port)

    try:
        import uvicorn
        from fastapi import FastAPI

        from nemoguardrails.server import api
        from nemoguardrails.server.metrics import (
            MetricsExporterConfigError,
            shutdown_metrics_exporter,
            start_metrics_exporter,
        )
        from nemoguardrails.telemetry import DeploymentTypeEnum, set_deployment_type
    except ImportError:
        typer.secho(
            "Server dependencies are missing. Install them with: pip install nemoguardrails[server]",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)

    # Claim API deployment context before the first LLMRails instance can be
    # constructed. This also covers prefixed mounts, where the mounted app's
    # lifespan may not run before request handling.
    set_deployment_type(DeploymentTypeEnum.API.value)

    if config:
        # We make sure there is no trailing separator, as that might break things in
        # single config mode.
        setattr(
            api.app,
            "rails_config_path",
            os.path.expanduser(config[0].rstrip(os.path.sep)),
        )
    else:
        # If we don't have a config, we try to see if there is a local config folder
        local_path = os.getcwd()
        local_configs_path = os.path.join(local_path, "config")

        if os.path.exists(local_configs_path):
            setattr(api.app, "rails_config_path", local_configs_path)

    if verbose:
        logging.getLogger().setLevel(logging.INFO)

    if disable_chat_ui:
        setattr(api.app, "disable_chat_ui", True)

    if auto_reload:
        setattr(api.app, "auto_reload", True)

    if prefix:
        server_app = FastAPI()
        server_app.mount(prefix, api.app)
    else:
        server_app = api.app

    if default_config_id:
        api.set_default_config_id(default_config_id)  # Call function

    # Start the exporter here rather than relying on the lifespan alone: with
    # --prefix the mounted app's lifespan never runs, and a configuration error
    # should stop the server before it binds the API port.
    try:
        start_metrics_exporter()
    except MetricsExporterConfigError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(1)

    try:
        uvicorn.run(server_app, port=port, log_level="info", host="0.0.0.0")
    finally:
        shutdown_metrics_exporter()


def _forward_metrics_options(exporter: Optional[str], host: Optional[str], port: Optional[int]) -> None:
    """Set the `NEMO_GUARDRAILS_SERVER_METRICS_*` variable of each metrics flag given, leaving the others alone."""
    if exporter is not None:
        os.environ["NEMO_GUARDRAILS_SERVER_METRICS_EXPORTER"] = exporter
    if host is not None:
        os.environ["NEMO_GUARDRAILS_SERVER_METRICS_HOST"] = host
    if port is not None:
        os.environ["NEMO_GUARDRAILS_SERVER_METRICS_PORT"] = str(port)


_HOOKS_SERVER_INFO_LOGGERS = ("nemoguardrails.server", "nemoguardrails.guardrails", "nemoguardrails.llm.clients.base")


@app.command("hooks-server")
def hooks_server(
    config: List[Path] = typer.Option(
        ...,
        exists=True,
        help="Path to the configuration directory or file whose tool-call rails check the agents' tool calls.",
    ),
    host: str = typer.Option(
        default="127.0.0.1",
        help="The interface to listen on. The server has no authentication, so the default is loopback only.",
    ),
    port: int = typer.Option(default=8100, help="The port the server listens on."),
    metrics_exporter: Optional[str] = typer.Option(default=None, help=_METRICS_EXPORTER_HELP),
    metrics_host: Optional[str] = typer.Option(
        default=None,
        help="Interface for the Prometheus scrape endpoint. Overrides NEMO_GUARDRAILS_SERVER_METRICS_HOST (default 127.0.0.1).",
    ),
    metrics_port: Optional[int] = typer.Option(
        default=None,
        help="Port for the Prometheus scrape endpoint. Overrides NEMO_GUARDRAILS_SERVER_METRICS_PORT (default 9465).",
    ),
):
    """Start a NeMo Guardrails hooks server, which checks agents' tool calls before they run."""
    # One config is the whole policy, so a second one is refused rather than dropped.
    if len(config) > 1:
        typer.secho("The hooks server takes exactly one --config.", fg=typer.colors.RED)
        raise typer.Exit(1)

    # Forwarded as the `server` command forwards them, so the app's lifespan reads the same settings.
    _forward_metrics_options(metrics_exporter, metrics_host, metrics_port)

    try:
        import uvicorn

        from nemoguardrails.server.hooks.app import create_hooks_app, metrics_exporter_settings
        from nemoguardrails.server.metrics import (
            MetricsExporterConfigError,
            shutdown_metrics_exporter,
            start_metrics_exporter,
        )
    except ImportError:
        typer.secho(
            "Server dependencies are missing. Install them with: pip install nemoguardrails[server]",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)

    # Root stays at WARNING: other loggers log content at INFO, such as a judge's prompt holding the tool's arguments.
    logging.basicConfig()
    logging.getLogger().setLevel(logging.WARNING)
    for name in _HOOKS_SERVER_INFO_LOGGERS:
        logging.getLogger(name).setLevel(logging.INFO)

    try:
        hooks_app = create_hooks_app(RailsConfig.from_path(str(config[0])))
    except ValidationError as e:
        typer.secho(f"Invalid configuration: {_validation_error_summary(e)}", fg=typer.colors.RED)
        raise typer.Exit(1)
    except (ValueError, yaml.YAMLError) as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(1)

    # The lifespan starts it too, as the main server's does, but an exporter that can't start would then fail the
    # app's startup with a traceback. Started here, once the config is accepted, it exits 1 with the reason instead.
    try:
        start_metrics_exporter(metrics_exporter_settings())
    except MetricsExporterConfigError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(1)

    try:
        uvicorn.run(hooks_app, host=host, port=port, log_level="info")
    finally:
        shutdown_metrics_exporter()


def _validation_error_summary(error: ValidationError) -> str:
    """Each failing field and why, without the input values, which can hold a model's credentials."""
    return "; ".join(
        f"{'.'.join(str(part) for part in detail['loc']) or 'config'}: {detail['msg']}"
        for detail in error.errors(include_url=False, include_input=False)
    )


@app.command()
def convert(
    path: str = typer.Argument(..., help="The path to the file or directory to migrate."),
    from_version: ColangVersions = typer.Option(
        default=ColangVersions.one,
        help=f"The version of the colang files to migrate from. Available options: {_COLANG_VERSIONS}.",
    ),
    verbose: bool = typer.Option(
        default=False,
        help="If the migration should be verbose and output detailed logs.",
    ),
    validate: bool = typer.Option(
        default=False,
        help="If the migration should validate the output using Colang Parser.",
    ),
    use_active_decorator: bool = typer.Option(
        default=True,
        help="If the migration should use the active decorator.",
    ),
    include_main_flow: bool = typer.Option(
        default=True,
        help="If the migration should add a main flow to the config.",
    ),
):
    """Convert Colang files and configs from older version to the latest."""

    if verbose:
        logging.getLogger().setLevel(logging.INFO)

    absolute_path = os.path.abspath(path)

    # Typer CLI args have to use an enum, not literal. Convert to Literal here
    from_version_literal: Literal["1.0", "2.0-alpha"] = from_version.value

    migrate(
        path=absolute_path,
        include_main_flow=include_main_flow,
        use_active_decorator=use_active_decorator,
        from_version=from_version_literal,
        validate=validate,
    )


def _holds_actions(path: Path) -> bool:
    """Whether *path* has the `actions.py` file or `actions/` folder that the action dispatcher loads."""
    return (path / "actions.py").is_file() or (path / "actions").is_dir()


def _require_interface(host: str) -> str:
    """Reject an empty or blank `--host`, which Uvicorn would bind to every interface."""
    if not host.strip():
        raise typer.BadParameter("must name an interface, such as 127.0.0.1, or 0.0.0.0 for all interfaces.")
    return host


def _checked_actions_paths(actions_paths: List[Path]) -> List[Path]:
    """Resolve *actions_paths*, exiting if one holds no actions or names a directory already given."""
    checked: List[Path] = []
    for path in (actions_path.resolve() for actions_path in actions_paths):
        if not _holds_actions(path):
            typer.secho(f"--actions-path {path} has no actions.py file or actions/ folder.", fg=typer.colors.RED)
            raise typer.Exit(1)
        if path in checked:
            typer.secho(f"--actions-path {path} is given more than once.", fg=typer.colors.RED)
            raise typer.Exit(1)
        checked.append(path)
    return checked


@app.command("actions-server")
def action_server(
    host: str = typer.Option(
        default="127.0.0.1",
        callback=_require_interface,
        help="The interface to listen on. The server has no authentication, so the default is loopback only.",
    ),
    port: int = typer.Option(default=8001, help="The port that the server should listen on. "),
    actions_path: List[Path] = typer.Option(
        default=[],
        exists=True,
        file_okay=False,
        # No `resolve_path`: Click would turn an empty value into the working directory before checking it.
        help="A directory whose actions.py file and actions/ folder hold custom actions to serve. "
        "Repeat it for more directories. Without it, the server serves only the library's actions.",
    ),
):
    """Start a NeMo Guardrails actions server."""
    actions_paths = _checked_actions_paths(actions_path)

    try:
        import uvicorn

        from nemoguardrails.actions_server.factory import create_app
    except ImportError:
        typer.secho(
            "Server dependencies are missing. Install them with: pip install nemoguardrails[server]",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)

    uvicorn.run(create_app(actions_paths), port=port, log_level="info", host=host)


@app.command()
def find_providers(
    list_only: bool = typer.Option(False, "--list", "-l", help="Just list all available providers"),
):
    """List and select LLM providers interactively.

    This command provides an interactive interface to explore and select LLM providers.
    It supports both text completion and chat completion model providers.

    When run without options:
    1. First, you'll be prompted to select a provider type:
    - Type to filter between "text completion" and "chat completion"
    - Use arrow keys to navigate through matches
    - Press Tab to autocomplete
    - Press Enter to select

    2. Then, you'll be prompted to select a specific provider:
    - Type to filter through available providers
    - Use arrow keys to navigate through matches
    - Press Tab to autocomplete
    - Press Enter to select

    When run with --list:
    - Simply lists all available providers
    - No selection is made
    """
    if list_only:
        _list_providers()
        return

    result = select_provider_with_type()
    if result:
        provider_type, provider = result
        typer.echo(f"\nSelected {provider_type} provider: {provider}")
    else:
        typer.echo("No provider selected.")


def version_callback(value: bool):
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def cli(
    _: Optional[bool] = typer.Option(None, "-v", "--version", callback=version_callback, is_eager=True),
):
    pass
