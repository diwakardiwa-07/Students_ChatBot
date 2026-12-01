import pytest

from src.agent.tools.calculator import calculator, evaluate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("60/90*100", 66.67),
        ("85000*0.5", 42500.0),
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("-5 + 2", -3),
        ("2 ** 10", 1024),
        ("10 % 3", 1),
    ],
)
def test_evaluate(expression, expected):
    assert evaluate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').system('ls')", "open('x')", "a + 1", "[1, 2]", "9 ** 999999"],
)
def test_rejects_unsafe_or_invalid_input(expression):
    assert calculator.invoke({"expression": expression}).startswith("Error")


def test_division_by_zero():
    assert calculator.invoke({"expression": "1/0"}) == "Error: division by zero"
