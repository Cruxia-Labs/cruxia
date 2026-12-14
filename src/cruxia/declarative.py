"""Strict AST-Allowlisted Declarative Tensor Expression Parser (`cruxia.declarative`).

Parses `--declarative-op "<expr>"` strictly via `ast.parse(expr, mode="eval")` using:
  1. An explicit AST node class allowlist (no statements, imports, lambdas, comprehensions, or f-strings).
  2. Zero `_` / `__` private or dunder identifiers/attributes.
  3. An explicit pure-math `torch.*` / `torch.nn.functional.*` (`F.*`) / `torch.special.*` / `torch.linalg.*`
     and out-of-place tensor method allowlist — hard-blocking `torch.load`, `torch.save`, `torch.jit.*`,
     `torch.hub.*`, `torch.export.*`, `open`, `eval`, `exec`, `os`, `sys`, `subprocess`, `socket`, and
     non-existent `torch.*` attributes.
  4. Deterministic sample input synthesis for immediate 12-gate `FP64` qualification & local compilation.
"""
from __future__ import annotations

import ast
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeclarativeASTViolationError(ValueError):
    """Raised when a `--declarative-op` expression violates the pure tensor AST allowlist."""


_IDENTIFIER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_EINSUM_EQ_RE = re.compile(r"^[A-Za-z.,\-> ]{1,64}$")

_FORBIDDEN_NAMES: frozenset[str] = frozenset({
    "builtins",
    "breakpoint",
    "compile",
    "ctypes",
    "delattr",
    "dir",
    "eval",
    "exec",
    " exit",
    "exit",
    "getattr",
    "globals",
    "hasattr",
    "help",
    "import",
    "importlib",
    "input",
    "locals",
    "memoryview",
    "object",
    "open",
    "os",
    "pathlib",
    "pickle",
    "print",
    "quit",
    "setattr",
    "shutil",
    "socket",
    "subprocess",
    "sys",
    "type",
    "urllib",
    "vars",
})

_ALLOWED_TORCH_DTYPE_ATTRS: frozenset[str] = frozenset({
    "bfloat16",
    "bool",
    "float16",
    "float32",
    "float64",
    "half",
    "int32",
    "int64",
    "e",
    "pi",
})

_ALLOWED_TORCH_FUNCS: frozenset[str] = frozenset({
    "abs",
    "acos",
    "acosh",
    "add",
    "addcmul",
    "addcdiv",
    "addmm",
    "amax",
    "amin",
    "any",
    "all",
    "argmax",
    "argmin",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "baddbmm",
    "bmm",
    "cat",
    "ceil",
    "chunk",
    "clamp",
    "clamp_max",
    "clamp_min",
    "clip",
    "concat",
    "cos",
    "cosh",
    "cross",
    "cummax",
    "cummin",
    "cumprod",
    "cumsum",
    "diag",
    "diagonal",
    "diff",
    "div",
    "dot",
    "einsum",
    "eq",
    "erf",
    "erfc",
    "erfinv",
    "exp",
    "exp2",
    "expm1",
    "flatten",
    "flip",
    "floor",
    "fmax",
    "fmin",
    "fmod",
    "frac",
    "full_like",
    "gather",
    "ge",
    "gt",
    "hypot",
    "isfinite",
    "isinf",
    "isnan",
    "kron",
    "le",
    "lerp",
    "log",
    "log10",
    "log1p",
    "log2",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "logsumexp",
    "lt",
    "matmul",
    "max",
    "maximum",
    "mean",
    "median",
    "min",
    "minimum",
    "mm",
    "mul",
    "mv",
    "nan_to_num",
    "narrow",
    "ne",
    "neg",
    "norm",
    "ones_like",
    "outer",
    "permute",
    "polar",
    "pow",
    "prod",
    "rad2deg",
    "deg2rad",
    "reciprocal",
    "relu",
    "remainder",
    "repeat_interleave",
    "reshape",
    "roll",
    "round",
    "rsqrt",
    "select",
    "sigmoid",
    "sign",
    "sin",
    "sinc",
    "sinh",
    "softmax",
    "sort",
    "split",
    "sqrt",
    "square",
    "squeeze",
    "stack",
    "std",
    "sub",
    "sum",
    "swapaxes",
    "swapdims",
    "t",
    "take_along_dim",
    "tan",
    "tanh",
    "tensordot",
    "tile",
    "topk",
    "trace",
    "transpose",
    "tril",
    "triu",
    "true_divide",
    "trunc",
    "unbind",
    "unsqueeze",
    "var",
    "vstack",
    "hstack",
    "dstack",
    "where",
    "zeros_like",
})

_ALLOWED_F_FUNCS: frozenset[str] = frozenset({
    "adaptive_avg_pool1d",
    "adaptive_avg_pool2d",
    "avg_pool1d",
    "avg_pool2d",
    "celu",
    "cosine_similarity",
    "cross_entropy",
    "elu",
    "gelu",
    "glu",
    "group_norm",
    "hardshrink",
    "hardsigmoid",
    "hardswish",
    "hardtanh",
    "huber_loss",
    "kl_div",
    "l1_loss",
    "layer_norm",
    "leaky_relu",
    "linear",
    "log_softmax",
    "logsigmoid",
    "max_pool1d",
    "max_pool2d",
    "mish",
    "mse_loss",
    "normalize",
    "one_hot",
    "pad",
    "pairwise_distance",
    "pdist",
    "prelu",
    "relu",
    "relu6",
    "rms_norm",
    "rrelu",
    "scaled_dot_product_attention",
    "selu",
    "sigmoid",
    "silu",
    "smooth_l1_loss",
    "soft_margin_loss",
    "softmax",
    "softmin",
    "softplus",
    "softshrink",
    "softsign",
    "tanh",
    "tanhshrink",
    "threshold",
    "triplet_margin_loss",
})

_ALLOWED_SPECIAL_FUNCS: frozenset[str] = frozenset({
    "entr",
    "erf",
    "erfc",
    "erfcx",
    "erfinv",
    "exp2",
    "expm1",
    "expit",
    "gammaln",
    "i0",
    "i0e",
    "i1",
    "i1e",
    "log1p",
    "log_ndtr",
    "log_softmax",
    "logit",
    "ndtr",
    "ndtri",
    "sinc",
    "softmax",
    "xlog1py",
    "xlogy",
})

_ALLOWED_LINALG_FUNCS: frozenset[str] = frozenset({
    "cross",
    "det",
    "diagonal",
    "matmul",
    "matrix_norm",
    "multi_dot",
    "norm",
    "qr",
    "slogdet",
    "svdvals",
    "vecdot",
    "vector_norm",
})

_ALLOWED_TENSOR_METHODS_AND_PROPS: frozenset[str] = frozenset({
    "T",
    "abs",
    "acos",
    "acosh",
    "add",
    "all",
    "amax",
    "amin",
    "any",
    "argmax",
    "argmin",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "bfloat16",
    "bool",
    "ceil",
    "chunk",
    "clamp",
    "clip",
    "clone",
    "contiguous",
    "cos",
    "cosh",
    "cumprod",
    "cumsum",
    "detach",
    "diagonal",
    "diff",
    "dim",
    "div",
    "double",
    "dtype",
    "eq",
    "erf",
    "erfc",
    "exp",
    "expand",
    "expand_as",
    "expm1",
    "flatten",
    "flip",
    "float",
    "floor",
    "frac",
    "gather",
    "ge",
    "gt",
    "half",
    "int",
    "isfinite",
    "isinf",
    "isnan",
    "le",
    "lerp",
    "log",
    "log10",
    "log1p",
    "log2",
    "log_softmax",
    "logsumexp",
    "lt",
    "masked_fill",
    "matmul",
    "max",
    "maximum",
    "mean",
    "min",
    "minimum",
    "mm",
    "mul",
    "ndim",
    "narrow",
    "ne",
    "neg",
    "norm",
    "numel",
    "permute",
    "pow",
    "prod",
    "reciprocal",
    "relu",
    "repeat",
    "repeat_interleave",
    "reshape",
    "roll",
    "round",
    "rsqrt",
    "select",
    "shape",
    "sigmoid",
    "sign",
    "sin",
    "sinh",
    "size",
    "softmax",
    "sort",
    "split",
    "sqrt",
    "square",
    "squeeze",
    "std",
    "sub",
    "sum",
    "swapaxes",
    "swapdims",
    "t",
    "tan",
    "tanh",
    "tile",
    "to",
    "topk",
    "transpose",
    "tril",
    "triu",
    "trunc",
    "type_as",
    "unbind",
    "unsqueeze",
    "var",
    "view",
    "view_as",
    "where",
})

_ALLOWED_AST_NODE_TYPES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.Call,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Name,
    ast.Load,
    ast.Attribute,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.Subscript,
    ast.Slice,
    ast.keyword,
    # Operators
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.MatMult,
    ast.UAdd,
    ast.USub,
    ast.Invert,
    ast.Not,
    ast.And,
    ast.Or,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


def _extract_attr_chain(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _validate_namespace_chain(chain: list[str], *, is_call_target: bool) -> None:
    root = chain[0]
    if root == "torch":
        if len(chain) == 2:
            attr = chain[1]
            if not is_call_target and attr in _ALLOWED_TORCH_DTYPE_ATTRS and hasattr(torch, attr):
                return
            if is_call_target and attr in _ALLOWED_TORCH_FUNCS and callable(getattr(torch, attr, None)):
                return
            raise DeclarativeASTViolationError(
                f"FAIL_CLOSED_TORCH_ALLOWLIST: `torch.{attr}` is not an allowlisted pure tensor operator."
            )
        if len(chain) == 3 and chain[1] == "special":
            fn = chain[2]
            if is_call_target and fn in _ALLOWED_SPECIAL_FUNCS and callable(getattr(torch.special, fn, None)):
                return
            raise DeclarativeASTViolationError(
                f"FAIL_CLOSED_TORCH_ALLOWLIST: `torch.special.{fn}` is not allowlisted."
            )
        if len(chain) == 3 and chain[1] == "linalg":
            fn = chain[2]
            if is_call_target and fn in _ALLOWED_LINALG_FUNCS and callable(getattr(torch.linalg, fn, None)):
                return
            raise DeclarativeASTViolationError(
                f"FAIL_CLOSED_TORCH_ALLOWLIST: `torch.linalg.{fn}` is not allowlisted."
            )
        if len(chain) == 4 and chain[1] == "nn" and chain[2] == "functional":
            fn = chain[3]
            if is_call_target and fn in _ALLOWED_F_FUNCS and callable(getattr(F, fn, None)):
                return
            raise DeclarativeASTViolationError(
                f"FAIL_CLOSED_TORCH_ALLOWLIST: `torch.nn.functional.{fn}` is not allowlisted."
            )
        joined = ".".join(chain)
        raise DeclarativeASTViolationError(
            f"FAIL_CLOSED_TORCH_NAMESPACE: `{joined}` is forbidden in declarative tensor AST."
        )

    if root == "F":
        if len(chain) == 2 and is_call_target and chain[1] in _ALLOWED_F_FUNCS and callable(getattr(F, chain[1], None)):
            return
        joined = ".".join(chain)
        raise DeclarativeASTViolationError(
            f"FAIL_CLOSED_F_ALLOWLIST: `{joined}` is not an allowlisted `torch.nn.functional` operator."
        )


def validate_declarative_tensor_ast(expr: str) -> tuple[ast.Expression, list[str], set[str]]:
    """Parse and strictly validate `expr`, returning `(parsed_tree, ordered_var_names, used_ops)`."""
    raw = (expr or "").strip()
    if not raw:
        raise DeclarativeASTViolationError("FAIL_CLOSED_EMPTY_EXPR: Declarative tensor expression cannot be empty.")
    if len(raw) > 2048:
        raise DeclarativeASTViolationError("FAIL_CLOSED_EXPR_TOO_LONG: Declarative expression exceeds 2048 characters.")

    try:
        tree = ast.parse(raw, mode="eval")
    except SyntaxError as exc:
        raise DeclarativeASTViolationError(f"FAIL_CLOSED_AST_SYNTAX: Invalid pure expression syntax ({exc.msg}).") from exc

    assert isinstance(tree, ast.Expression)

    # Track strings specifically allowed ONLY as arg[0] of `torch.einsum`
    allowed_einsum_const_ids: set[int] = set()
    used_ops: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODE_TYPES):
            raise DeclarativeASTViolationError(
                f"FAIL_CLOSED_AST_NODE: AST node `{type(node).__name__}` is forbidden in declarative expressions."
            )

        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or not _IDENTIFIER_RE.match(node.attr):
                raise DeclarativeASTViolationError(
                    f"FAIL_CLOSED_DUNDER_OR_PRIVATE_ATTR: Attribute `{node.attr}` is prohibited."
                )

        if isinstance(node, ast.keyword):
            if node.arg is None or node.arg.startswith("_"):
                raise DeclarativeASTViolationError(
                    "FAIL_CLOSED_KEYWORD_SPLAT: `**kwargs` and private keyword names are prohibited."
                )

        if isinstance(node, ast.Call):
            for arg in node.args:
                if isinstance(arg, ast.Starred):
                    raise DeclarativeASTViolationError("FAIL_CLOSED_STARRED_ARGS: `*args` unpacking is prohibited.")
            chain = _extract_attr_chain(node.func)
            if isinstance(node.func, ast.Name):
                raise DeclarativeASTViolationError(
                    f"FAIL_CLOSED_DIRECT_CALL: Bare function call `{node.func.id}(...)` is prohibited."
                )
            if not isinstance(node.func, ast.Attribute):
                raise DeclarativeASTViolationError("FAIL_CLOSED_DYNAMIC_CALL: Dynamic callable expressions are prohibited.")

            if chain is not None and chain[0] in ("torch", "F"):
                _validate_namespace_chain(chain, is_call_target=True)
                used_ops.add(chain[-1])
                if chain == ["torch", "einsum"] and node.args and isinstance(node.args[0], ast.Constant):
                    eq = node.args[0].value
                    if isinstance(eq, str) and _EINSUM_EQ_RE.match(eq):
                        allowed_einsum_const_ids.add(id(node.args[0]))
            else:
                # Must be an allowlisted tensor method on a tensor expression
                if node.func.attr not in _ALLOWED_TENSOR_METHODS_AND_PROPS:
                    raise DeclarativeASTViolationError(
                        f"FAIL_CLOSED_TENSOR_METHOD: Tensor method `.{node.func.attr}(...)` is not allowlisted."
                    )
                used_ops.add(node.func.attr)

    # Second pass: check non-call attributes, constants, and variable names
    call_func_ids = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    parent_attr_values = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and id(node) not in call_func_ids and id(node) not in parent_attr_values:
            chain = _extract_attr_chain(node)
            if chain is not None and chain[0] in ("torch", "F"):
                _validate_namespace_chain(chain, is_call_target=False)
            else:
                if node.attr not in _ALLOWED_TENSOR_METHODS_AND_PROPS:
                    raise DeclarativeASTViolationError(
                        f"FAIL_CLOSED_TENSOR_ATTR: Attribute `.{node.attr}` is not allowlisted."
                    )

        if isinstance(node, ast.Constant):
            val = node.value
            if val is None or isinstance(val, (bool, int, float)):
                if isinstance(val, int) and abs(val) > 1_000_000_000:
                    raise DeclarativeASTViolationError("FAIL_CLOSED_CONSTANT_BOUND: Integer literal exceeds safety bound.")
                continue
            if isinstance(val, str) and id(node) in allowed_einsum_const_ids:
                continue
            raise DeclarativeASTViolationError(
                f"FAIL_CLOSED_LITERAL_TYPE: String/bytes literal `{type(val).__name__}` is prohibited in declarative AST."
            )

    var_names: list[str] = []
    seen_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            nm = node.id
            if nm.startswith("_") or not _IDENTIFIER_RE.match(nm):
                raise DeclarativeASTViolationError(f"FAIL_CLOSED_IDENTIFIER: `{nm}` is prohibited.")
            if nm in _FORBIDDEN_NAMES:
                raise DeclarativeASTViolationError(f"FAIL_CLOSED_FORBIDDEN_SYMBOL: `{nm}` is prohibited.")
            if nm in ("torch", "F"):
                continue
            if nm not in seen_vars:
                seen_vars.add(nm)
                var_names.append(nm)

    if not var_names:
        raise DeclarativeASTViolationError(
            "FAIL_CLOSED_NO_TENSOR_INPUTS: Declarative tensor expression must reference at least 1 input tensor variable."
        )
    if len(var_names) > 8:
        raise DeclarativeASTViolationError(
            f"FAIL_CLOSED_TOO_MANY_INPUTS: Declarative expression references {len(var_names)} variables (max 8)."
        )

    return tree, var_names, used_ops


def _compile_validated_ast_callable(tree: ast.Expression, var_names: list[str]) -> Any:
    """Compile an already-validated `ast.Expression` into a pure TorchDynamo-traceable Python function."""
    fn_def = ast.FunctionDef(
        name="_cruxia_declarative_fn",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=nm) for nm in var_names],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        ),
        body=[ast.Return(value=tree.body)],
        decorator_list=[],
    )
    mod_ast = ast.Module(body=[fn_def], type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    code_obj = compile(mod_ast, "<cruxia_declarative_op>", "exec")
    ns: dict[str, Any] = {
        "torch": torch,
        "F": F,
    }
    exec(code_obj, ns)  # noqa: S102 - AST node-allowlisted `mode="eval"` expression
    compiled_fn = ns["_cruxia_declarative_fn"]
    for sym in compiled_fn.__code__.co_names:
        if sym.startswith("_") or sym in _FORBIDDEN_NAMES:
            raise DeclarativeASTViolationError(f"FAIL_CLOSED_BYTECODE_SYMBOL: `{sym}` prohibited.")
    return compiled_fn


class DeclarativeTensorOpModule(nn.Module):
    """Pure `nn.Module` wrapper executing a validated declarative tensor AST expression."""

    def __init__(self, expr: str, compiled_fn: Any, var_names: list[str]) -> None:
        super().__init__()
        self.expr = expr
        self._fn = compiled_fn
        self.var_names = tuple(var_names)

    def forward(self, *tensors: torch.Tensor) -> Any:
        return self._fn(*tensors)


def _extract_einsum_var_shapes(tree: ast.Expression, var_names: list[str]) -> dict[str, tuple[int, ...]]:
    """Infer exact tensor shapes for `torch.einsum('<eq>', ...)` arguments from the subscript string."""
    shapes: dict[str, tuple[int, ...]] = {}
    dim_pool = [2, 16, 32, 24, 8, 12, 20, 4]
    letter_dims: dict[str, int] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _extract_attr_chain(node.func)
        if chain == ["torch", "einsum"] and len(node.args) >= 2 and isinstance(node.args[0], ast.Constant):
            eq = str(node.args[0].value)
            lhs = eq.split("->", 1)[0]
            specs = [s.strip() for s in lhs.split(",")]
            for spec, arg_node in zip(specs, node.args[1:]):
                if isinstance(arg_node, ast.Name) and arg_node.id in var_names and spec.isalpha():
                    dims: list[int] = []
                    for ch in spec:
                        if ch not in letter_dims:
                            letter_dims[ch] = dim_pool[len(letter_dims) % len(dim_pool)]
                        dims.append(letter_dims[ch])
                    shapes[arg_node.id] = tuple(dims)
    return shapes


def _synthesize_candidate_arg_sets(
    tree: ast.Expression,
    var_names: list[str],
    used_ops: set[str],
    device: str,
) -> list[tuple[torch.Tensor, ...]]:
    """Build candidate deterministic sample input tuples tailored to the expression's tensor operators."""
    is_sdpa = "scaled_dot_product_attention" in used_ops or set(var_names).issuperset({"q", "k", "v"})
    is_ce = "cross_entropy" in used_ops
    is_2d_mm = bool(used_ops & {"mm", "addmm", "mv", "dot", "outer"})
    einsum_shapes = _extract_einsum_var_shapes(tree, var_names)

    def _build_set(default_shape: tuple[int, ...], mask_shape: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
        g = torch.Generator(device="cpu").manual_seed(2026011)
        out: list[torch.Tensor] = []
        for idx, nm in enumerate(var_names):
            low = nm.lower()
            if is_ce and (low in ("target", "targets", "label", "labels") or idx == 1):
                t = torch.randint(0, default_shape[-1], (default_shape[0],), generator=g, dtype=torch.int64).to(device)
                out.append(t)
                continue
            if "mask" in low:
                t = (torch.rand(mask_shape, generator=g) > 0.25).to(device=device, dtype=torch.bool)
                out.append(t)
                continue
            if low in ("weight", "gamma", "rms_weight"):
                shp = (default_shape[-1],)
                t = (0.85 + 0.2 * torch.randn(shp, generator=g, dtype=torch.float32)).to(device).detach()
                t.requires_grad_(True)
                out.append(t)
                continue
            if low in ("bias", "beta"):
                shp = (default_shape[-1],)
                t = (0.1 * torch.randn(shp, generator=g, dtype=torch.float32)).to(device).detach()
                t.requires_grad_(True)
                out.append(t)
                continue
            if low in ("cos", "sin") and len(default_shape) == 4:
                shp = (1, 1, default_shape[2], default_shape[3])
                t = torch.randn(shp, generator=g, dtype=torch.float32).to(device).detach()
                t.requires_grad_(False)
                out.append(t)
                continue

            shp_override = einsum_shapes.get(nm)
            t = (torch.randn(shp_override or default_shape, generator=g, dtype=torch.float32) * 0.8).to(device).detach()
            t.requires_grad_(True)
            out.append(t)
        return tuple(out)

    candidates: list[tuple[torch.Tensor, ...]] = []
    if is_sdpa:
        candidates.append(_build_set((2, 4, 16, 32), (2, 4, 16, 16)))
    if is_ce:
        candidates.append(_build_set((8, 32), (8,)))
    if is_2d_mm:
        candidates.append(_build_set((16, 16), (16, 16)))
    candidates.append(_build_set((2, 16, 32), (2, 16, 32)))
    candidates.append(_build_set((2, 16, 32), (2, 16)))
    candidates.append(_build_set((16, 16), (16, 16)))
    return candidates


def parse_and_build_declarative_workload(
    expr: str,
    *,
    device: str = "cpu",
) -> tuple[DeclarativeTensorOpModule, tuple[torch.Tensor, ...]]:
    """Validate `--declarative-op` AST strictly and return `(DeclarativeTensorOpModule, sample_inputs)`."""
    tree, var_names, used_ops = validate_declarative_tensor_ast(expr)
    compiled_fn = _compile_validated_ast_callable(tree, var_names)
    mod = DeclarativeTensorOpModule(expr.strip(), compiled_fn, var_names)

    candidates = _synthesize_candidate_arg_sets(tree, var_names, used_ops, device=device)
    last_exc: Exception | None = None
    for cand_args in candidates:
        try:
            with torch.no_grad():
                probe_in = [t.detach().clone() for t in cand_args]
                res = mod(*probe_in)
            first = res[0] if isinstance(res, (tuple, list)) and res else res
            if isinstance(first, torch.Tensor):
                return mod, cand_args
        except Exception as exc:
            last_exc = exc

    if last_exc is not None:
        # Still return default 3D tensors so runtime errors are captured into a failed receipt cleanly if valid AST
        return mod, candidates[0]
    return mod, candidates[0]
