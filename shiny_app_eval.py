from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import get_model
from inspect_ai.scorer import model_graded_qa, accuracy
from inspect_ai.solver import generate, system_message

DESIRED_RESPONSE = (
    "A functional Shiny for Python tip calculator app that includes:\n"
    "1. Input fields for bill amount and tip percentage\n"
    "2. Calculation logic to compute tip amount and total\n"
    "3. Display of calculated results\n"
    "4. Should allow ability to split tips among n people\n"
    "5. Should not use @output in server functions"
)

CUSTOM_INSTRUCTIONS = """
Please evaluate the provided answer against the given criterion using chain-of-thought reasoning.

First, analyze the answer step by step:
1. Check if it includes input fields for bill amount and tip percentage
2. Verify there is calculation logic for tip amount and total
3. Confirm it displays calculated results
4. Check if it allows splitting tips among n people
5. Verify it does not use @output in server functions

Then provide your reasoning for the grade, explaining what the answer does well and what it might be missing.

Finally, provide your grade in the format: GRADE: C (for correct) , GRADE: P (for partial) or GRADE: I (for incorrect).
"""

CLAUDE_SONNET_3_7 = "anthropic/bedrock/us.anthropic.claude-3-7-sonnet-20250219-v1:0"
CLAUDE_HAIKU_3_5 = "anthropic/bedrock/us.anthropic.claude-3-5-haiku-20241022-v1:0"


@task
def tip_calculator_task():
    return Task(
        dataset=[
            Sample(
                input="Create a Shiny for Python tip calculator app with "
                "input fields for bill amount and tip percentage, ability to split tips among n people "
                "and outputs showing tip amount and total.",
                target=DESIRED_RESPONSE,
                id="tip_calculator_001",
            )
        ],
        solver=[
            system_message("NEVER add @output in server function within the shiny code. Do not use sidebar in the UI."), 
            generate()
        ],
        scorer=model_graded_qa(
            instructions=CUSTOM_INSTRUCTIONS,
            partial_credit=True,
            model=[
                CLAUDE_SONNET_3_7,
                CLAUDE_HAIKU_3_5,
            ],
        ),
        metrics=[accuracy()],
        model=get_model(CLAUDE_SONNET_3_7),
    )