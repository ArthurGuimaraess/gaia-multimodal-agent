"""Educational GAIA agent bootstrap.

The current implementation uses module-level runtime state.
Use one agent configuration per process.
Concurrent independent configurations are not supported.
"""

from groq import Groq
from pathlib import Path
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition

import agent_components as components


def build_agent(api_key, attachments, vision_extractor,
                model="openai/gpt-oss-120b", *,
                attachment_root=None):

    if attachments and attachment_root is None:
        raise ValueError(
            "attachment_root is required when attachments are supplied."
        )

    root = Path(
        attachment_root if attachment_root is not None
        else Path.cwd() / "data"
    ).resolve()

    validated = {}

    for task_id, path in attachments.items():
        resolved = Path(path).resolve(strict=True)

        if not resolved.is_file():
            raise ValueError("Attachment must be a regular file.")

        if not resolved.is_relative_to(root):
            raise ValueError("Attachment outside authorized directory.")

        validated[task_id] = resolved

    components.GAIA_FILES = root
    components.downloaded_files = validated

    components.extract_text = vision_extractor
    components.gaia_audio_client = Groq(
        api_key=api_key,
        max_retries=0
    )

    components.gaia_tools = [
        components.gaia_web_search,
        components.gaia_read_webpage,
        components.gaia_find_in_page,
        components.gaia_read_document,
        components.gaia_transcribe_audio,
        components.gaia_analyze_image,
        components.gaia_calculator
    ]

    components.gaia_llm = ChatGroq(
        model=model,
        api_key=api_key,
        temperature=0,
        max_tokens=1024,
        max_retries=0,
        timeout=120
    )

    components.gaia_llm_with_tools = (
        components.gaia_llm.bind_tools(
            components.gaia_tools,
            parallel_tool_calls=False
        )
    )

    components.gaia_original_invoke = (
        components.gaia_llm_with_tools.invoke
    )

    components.gaia_tool_executor = ToolNode(
        components.gaia_tools
    )

    builder = StateGraph(components.GaiaState)

    builder.add_node(
        "assistant",
        components.gaia_assistant
    )

    builder.add_node(
        "tools",
        components.gaia_guarded_tools
    )

    builder.add_edge(START, "assistant")

    builder.add_conditional_edges(
        "assistant",
        tools_condition
    )

    builder.add_edge("tools", "assistant")

    return builder.compile()
