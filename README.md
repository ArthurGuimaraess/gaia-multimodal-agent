# GAIA Multimodal Research Agent

An educational multimodal research agent built with
LangGraph during the Hugging Face Agents Course.

Developed by Arthur Guimarães as an independent
AI engineering portfolio project.

## Overview

The agent combines language models, external research
tools and local multimodal processing to investigate
complex questions.

Its architecture includes bounded research iterations,
context management, attachment access controls and
tool orchestration.

## Architecture

```mermaid
flowchart TD
    A[User question] --> B[LangGraph assistant]
    B --> C{Tool required?}
    C -->|Yes| D[Guarded tool execution]
    D --> E[Research and multimodal tools]
    E --> B
    C -->|No| F[Final response]
```

## Capabilities

- Web search and webpage extraction
- Document and spreadsheet processing
- Audio transcription
- Local vision model integration
- Restricted arithmetic evaluation
- Task-specific attachment access
- Bounded research iterations
- API rate-limit handling
- Context management

## Official GAIA evaluation

The original course implementation was evaluated
through the official Hugging Face Agents Course
scoring service on January 1, 2027.

| Metric | Result |
|---|---:|
| Official score | 30% |
| Correct answers | 6/20 |
| Attempted questions | 16/20 |
| Unattempted questions | 4/20 |

This result belongs to the original course execution,
not a new benchmark run of this repository.

The exported implementation subsequently received
portability corrections and offline regression tests.

No restricted benchmark questions, answers,
attachments or submission checkpoints are distributed
with this repository.

## Offline validation

| Test category | Passed |
|---|---:|
| Calculator | 6/6 |
| URL validation | 6/6 |
| Attachment controls | 6/6 |
| Agent graph | 3/3 |
| Total | 21/21 |

The tests use synthetic documents, mocked DNS
resolution and simulated language model responses.

These results do not establish live inference accuracy
or production-grade security.

## Repository structure

```text
gaia-multimodal-agent/
    agent.py
    agent_components.py
    vision.py
    requirements.txt
    tests/
        test_agent.py
    README.md
    .gitignore
```

## Installation

Python 3.11 or later is recommended.
Compatibility across all Python versions has not
been independently verified.

```bash
python -m venv .venv
```

Activate the virtual environment and install
the dependencies:

```bash
pip install -r requirements.txt
```

## Running offline tests

```bash
python -m unittest discover -s tests -v
```

No API credentials or live model inference
are required for the offline test suite.

## Basic usage

```python
import os

from agent import build_agent
from langchain_core.messages import HumanMessage

agent = build_agent(
    api_key=os.environ["GROQ_API_KEY"],
    attachments={},
    vision_extractor=None,
    model="openai/gpt-oss-120b",
)

result = agent.invoke({
    "task_id": "example",
    "messages": [
        HumanMessage(content="Calculate 6 * 7")
    ],
})

print(result["messages"][-1].content)
```

This example requires a valid Groq API key and
access to the configured model. Model availability
and provider pricing may change.

Vision processing requires a compatible vision
extractor. Audio transcription and web research
may require external services.

## Security and limitations

- Educational research prototype, not production software.
- One agent configuration per process is supported.
- Concurrent independent configurations are not supported.
- URL validation does not fully prevent DNS rebinding.
- External content may contain prompt injection.
- Live multimodal inference has not been independently
  revalidated after the portability corrections.
- Model availability and API quotas affect execution.
- Benchmark results are not evidence of general reliability.
- Do not expose this agent directly to untrusted users
  or sensitive infrastructure.

## Course and project references

- [Hugging Face Agents Course](https://huggingface.co/learn/agents-course)
- [Original Hugging Face Space](https://huggingface.co/spaces/ArthurGuimaraess/gaia_multimodal_research_agent)
- [GAIA benchmark](https://huggingface.co/datasets/gaia-benchmark/GAIA)
- [LangGraph](https://github.com/langchain-ai/langgraph)

This project was developed as part of an educational
course and is not an official Hugging Face product.

## Licensing

Third-party libraries, models and course materials
remain subject to their respective licenses.

No blanket redistribution license is asserted over
third-party material.

## Author

Arthur Guimarães

Independent AI developer focused on agentic AI,
retrieval systems and applied AI engineering.

- [GitHub](https://github.com/ArthurGuimaraess)
- [Portfolio](https://arthurguimaraes.dpdns.org/)
