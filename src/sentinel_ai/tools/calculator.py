"""A small arithmetic calculator with an AST allowlist and no code execution."""

import ast
import operator
from typing import Callable


class CalculatorError(ValueError):
    """Raised when an expression is invalid or outside calculator limits."""


_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_EXPRESSION_LENGTH = 200
_MAX_ABSOLUTE_RESULT = 1e100
_MAX_EXPONENT = 12


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise CalculatorError(f"Exponent must be between -{_MAX_EXPONENT} and {_MAX_EXPONENT}.")
        try:
            result = _BINARY_OPERATORS[type(node.op)](left, right)
        except (ArithmeticError, OverflowError) as exc:
            raise CalculatorError(f"Arithmetic error: {exc}") from None
        if not isinstance(result, (int, float)) or abs(result) > _MAX_ABSOLUTE_RESULT:
            raise CalculatorError("The result is outside the calculator's supported range.")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    raise CalculatorError("Use numeric values and basic arithmetic operators only.")


def calculate(expression: str) -> int | float:
    """Evaluate a basic arithmetic expression without using Python eval."""
    if not isinstance(expression, str) or not expression.strip():
        raise CalculatorError("Enter a non-empty arithmetic expression.")
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise CalculatorError("The expression is too long.")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, TypeError):
        raise CalculatorError("The expression is not valid arithmetic.") from None
    return _evaluate(tree)
