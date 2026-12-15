"""Read-only synthetic data for the reference demo."""

from meetstream_agent_adapter.contract import AdapterError
from meetstream_agent_adapter.tools import ToolSpec

PROJECTS = {
    "orion": {
        "owner": "Maya",
        "canary_percent": 10,
        "rollback_condition": "error rate above 2%",
    },
    "lyra": {
        "owner": "Leo",
        "canary_percent": 5,
        "rollback_condition": "p95 latency above 400 ms",
    },
}


async def lookup(args, context, operation_id):
    project = PROJECTS.get(args["project"].strip().lower())
    if project is None:
        raise AdapterError(
            "invalid_input", "Project is missing from the rollout registry"
        )
    return project


def project_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            "lookup_project",
            "Read the synthetic rollout registry for a project. Requires its name.",
            {
                "type": "object",
                "properties": {
                    "project": {"type": "string", "minLength": 1, "maxLength": 80}
                },
                "required": ["project"],
                "additionalProperties": False,
            },
            lookup,
            timeout=1,
        )
    ]
