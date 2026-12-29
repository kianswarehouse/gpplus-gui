"""Kernel expressions: base kernels joined with + - * / and parentheses.

The kernel composer edits a flat list of tokens (like an equation editor). This module
parses that list into a tree, checks it, writes the equation (LaTeX) and the GPplus code
for it. It has no torch or GPplus import: ``adapter.py`` builds the real kernel from the
same tree, so the GUI preview, the equation and the exported script always agree.

Token shapes (plain dicts, saved in the project file)::

    {"t": "k", "kind": "gaussian", "inputs": ["Sw", "A"], "ard": True, "power": 1.5, "nu": 2.5, "space": "log10"}
    {"t": "op", "v": "+"}          # one of + - * /
    {"t": "("}  {"t": ")"}
    {"t": "s"}                     # a learnable output scale sigma^2 = 10**s, multiplies a kernel

``inputs`` lists the continuous variables the kernel looks at; an empty list means all of them.
``space`` is how GP+ stores the kernel's hyperparameters: ``"log10"`` (GP+'s default, the model uses
``10**v``) or ``"linear"`` (the value itself, as in GPyTorch). ``nu`` is the Matern smoothness.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional, Union

LEAF_KINDS = {
    "gaussian": {"label": "Gaussian (RBF)", "short": "RBF", "cls": "GaussianKernel"},
    "power_exponential": {"label": "Power exponential", "short": "PowExp", "cls": "PowerExponentialKernelFixed"},
    "periodic": {"label": "Periodic", "short": "Periodic", "cls": "PeriodicKernel"},
    "cosine": {"label": "Cosine", "short": "Cosine", "cls": "CosineKernel"},
    "matern": {"label": "Matern", "short": "Matern", "cls": "MaternKernel"},
    "additive_gaussian": {"label": "Additive Gaussian (one RBF per input, averaged)", "short": "AddRBF",
                          "cls": "AdditiveGaussianKernel"},
    "rational_quadratic": {"label": "Rational quadratic", "short": "RQ", "cls": "RationalQuadraticKernel"},
    "linear": {"label": "Linear", "short": "Linear", "cls": "LinearKernel"},
    "polynomial": {"label": "Polynomial", "short": "Poly", "cls": "PolynomialKernel"},
    "constant": {"label": "Constant", "short": "Const", "cls": "ConstantKernel"},
}
MATERN_NUS = (0.5, 1.5, 2.5)
SPACES = {"log10": "log10 (GP+ default)", "linear": "linear (GPyTorch style)"}
# kernels with a lengthscale (roughness) and with a period
# hyperparameter roles of each kernel (GP+'s raw_<role> parameters)
KIND_ROLES = {
    "gaussian": ("lengthscale",), "power_exponential": ("lengthscale",), "periodic": ("lengthscale", "period"),
    "cosine": ("period",), "matern": ("lengthscale",), "additive_gaussian": ("lengthscale",),
    "rational_quadratic": ("lengthscale", "alpha"), "linear": ("variance", "offset"),
    "polynomial": ("variance", "offset"), "constant": ("level",),
}
HAS_LENGTHSCALE = tuple(k for k, r in KIND_ROLES.items() if "lengthscale" in r)
HAS_PERIOD = tuple(k for k, r in KIND_ROLES.items() if "period" in r)
NO_INPUTS = ("constant",)  # kernels that ignore the inputs
OPS = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}
OP_SYMBOL = {"+": "+", "-": "−", "*": "×", "/": "÷"}
# + and * of valid kernels are always valid kernels; - and / are not, so GP+ cannot train them.
UNSAFE_OPS = {"-", "/"}
UNSAFE_NOTE = ("A difference or quotient of kernels is not guaranteed to be a valid covariance: it can have "
               "negative eigenvalues, and then the GP is not defined. The Covariance tab previews it so you can "
               "see what goes wrong, but GP+ cannot train it or export it.")


def leaf(kind: str = "gaussian", inputs: Optional[list] = None, ard: bool = True, power: float = 1.5,
         nu: float = 2.5, space: str = "log10", degree: int = 2) -> dict:
    return {"t": "k", "kind": kind, "inputs": list(inputs or []), "ard": bool(ard), "power": float(power),
            "nu": float(nu), "space": space if space in SPACES else "log10", "degree": int(degree)}


def op(v: str) -> dict:
    return {"t": "op", "v": v}


LP, RP, SCALE = {"t": "("}, {"t": ")"}, {"t": "s"}
TIMES = {"t": "op", "v": "*"}


def _scaled(*parts) -> list[dict]:
    return [dict(SCALE), dict(TIMES), *parts]


PRESETS: dict[str, list[dict]] = {
    "GP+ default: σ² × RBF": _scaled(leaf()),
    "σ² × RBF + σ² × Periodic": _scaled(leaf()) + [op("+")] + _scaled(leaf("periodic")),
    "σ² × RBF × Periodic": _scaled(leaf(), op("*"), leaf("periodic")),
    "(σ² × RBF + σ² × Periodic) × RBF": [LP, *_scaled(leaf()), op("+"), *_scaled(leaf("periodic")), RP, op("*"), leaf()],
    "RBF alone (no output scale)": [leaf()],
    "σ² × RBF − σ² × RBF (invalid)": _scaled(leaf()) + [op("-")] + _scaled(leaf()),
}


# ---------------------------------------------------------------------------
# Tree
# ---------------------------------------------------------------------------
@dataclass
class Leaf:
    number: int  # 1-based, in reading order: k1, k2, ...
    token: dict
    pos: int  # index in the token list

    @property
    def kind(self) -> str:
        return self.token["kind"]


@dataclass
class BinOp:
    op: str
    left: "Node"
    right: "Node"


@dataclass
class Scale:
    """A learnable output scale 10**s multiplying ``child`` (a LogScaleKernel)."""

    number: int
    child: "Node"


Node = Union[Leaf, BinOp, Scale]


class ExprError(ValueError):
    def __init__(self, msg: str, pos: Optional[int] = None):
        super().__init__(msg)
        self.pos = pos  # token index to highlight, if any


def parse(tokens: list[dict]) -> Node:
    """Parse with the usual precedence: * and / bind tighter than + and -, left to right."""
    if not tokens:
        raise ExprError("The kernel box is empty. Drag a kernel into it.")
    pos = 0
    count = [0]

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def factor() -> Node:
        nonlocal pos
        t = peek()
        if t is None:
            raise ExprError("The expression ends with an operator. Add a kernel after it.", len(tokens) - 1)
        if t["t"] == "k":
            pos += 1
            count[0] += 1
            return Leaf(count[0], t, pos - 1)
        if t["t"] == "s":
            pos += 1
            return _Mark(pos - 1)
        if t["t"] == "(":
            start = pos
            pos += 1
            if peek() is not None and peek()["t"] == ")":
                raise ExprError("Empty parentheses. Put a kernel inside them.", start)
            node = expr()
            if peek() is None or peek()["t"] != ")":
                raise ExprError("A '(' is never closed. Add a ')'.", start)
            pos += 1
            return node
        if t["t"] == "op":
            where = "starts with" if pos == 0 else "has two operators in a row at"
            raise ExprError(f"The expression {where} '{OP_SYMBOL[t['v']]}'. Put a kernel there.", pos)
        raise ExprError("A ')' has no matching '('.", pos)

    def term() -> Node:
        nonlocal pos
        first = factor()
        marks = [first] if isinstance(first, _Mark) else []
        node = None if marks else first
        while peek() is not None and peek()["t"] == "op" and peek()["v"] in "*/":
            o = peek()["v"]
            op_pos = pos
            pos += 1
            nxt = factor()
            if isinstance(nxt, _Mark) or (o == "/" and node is None):
                if o == "/":
                    raise ExprError("σ² can only multiply a kernel, not divide or be divided.", op_pos)
                marks.append(nxt)
                continue
            node = nxt if node is None else BinOp(o, node, nxt)
        if marks and node is None:
            raise ExprError("σ² on its own is not a kernel. Multiply it by one: σ² × RBF.", marks[0].pos)
        if len(marks) > 1:
            raise ExprError("Two σ² in one product do the same job. Remove one.", marks[1].pos)
        return Scale(0, node) if marks else node

    def expr() -> Node:
        nonlocal pos
        node = term()
        while peek() is not None and peek()["t"] == "op" and peek()["v"] in "+-":
            o = peek()["v"]
            pos += 1
            node = BinOp(o, node, term())
        return node

    node = _number_scales(expr())
    if pos < len(tokens):
        t = tokens[pos]
        if t["t"] == ")":
            raise ExprError("A ')' has no matching '('.", pos)
        raise ExprError("Two terms sit next to each other. Put + − × or ÷ between them.", pos)
    return node


@dataclass
class _Mark:
    """A σ² token while parsing; ``term`` turns it into a Scale around the rest of the product."""

    pos: int


def _number_scales(node: Node, n: Optional[list] = None) -> Node:
    n = [0] if n is None else n
    if isinstance(node, Scale):
        n[0] += 1
        node.number = n[0]
        _number_scales(node.child, n)
    elif isinstance(node, BinOp):
        _number_scales(node.left, n)
        _number_scales(node.right, n)
    return node


def leaves(node: Node) -> list[Leaf]:
    if isinstance(node, Leaf):
        return [node]
    if isinstance(node, Scale):
        return leaves(node.child)
    return leaves(node.left) + leaves(node.right)


def ops_used(node: Node) -> set[str]:
    if isinstance(node, Leaf):
        return set()
    if isinstance(node, Scale):
        return ops_used(node.child)
    return {node.op} | ops_used(node.left) | ops_used(node.right)


def _is_sum(x: Node) -> bool:
    return isinstance(x, BinOp) and x.op in "+-"


# ---------------------------------------------------------------------------
# Checking against the current variables
# ---------------------------------------------------------------------------
def resolve_inputs(token: dict, continuous: list[str]) -> list[str]:
    """The inputs a kernel token acts on, in data order (all continuous inputs when none are picked)."""
    picked = token.get("inputs") or []
    if not picked:
        return list(continuous)
    return [c for c in continuous if c in picked]


def problems(tokens: list[dict], continuous: list[str]) -> list[str]:
    """Reasons the expression cannot be trained (empty = fine). Syntax errors come first."""
    try:
        tree = parse(tokens)
    except ExprError as exc:
        return [f"Kernel expression: {exc}"]
    out = []
    for lf in leaves(tree):
        if lf.kind not in LEAF_KINDS:
            out.append(f"Kernel k{lf.number}: unknown kernel {lf.kind!r}.")
        elif lf.token.get("inputs") and not resolve_inputs(lf.token, continuous):
            out.append(f"Kernel k{lf.number} uses {', '.join(lf.token['inputs'])}, which "
                       "are no longer continuous inputs. Pick its inputs again.")
        if lf.kind == "power_exponential" and not 1.0 <= float(lf.token.get("power", 1.5)) <= 2.0:
            out.append(f"Kernel k{lf.number}: power must be between 1 and 2.")
        if lf.kind == "polynomial" and not (float(lf.token.get("degree", 2)).is_integer()
                                            and 1 <= int(lf.token.get("degree", 2)) <= 10):
            out.append(f"Kernel k{lf.number}: polynomial degree must be a whole number from 1 to 10.")
        if lf.kind == "matern" and float(lf.token.get("nu", 2.5)) not in MATERN_NUS:
            out.append(f"Kernel k{lf.number}: Matern ν must be 0.5, 1.5 or 2.5.")
    if ops_used(tree) & UNSAFE_OPS:
        out.append("The kernel uses − or ÷, which GP+ cannot train (not a valid covariance in general).")
    return out


# ---------------------------------------------------------------------------
# Equation (LaTeX)
# ---------------------------------------------------------------------------
def _tex_name(name: str) -> str:
    """A variable name inside \\text{...} (LaTeX special characters escaped)."""
    out = []
    for ch in str(name):
        if ch in "#$%&_{}":
            out.append("\\" + ch)
        elif ch in "\\^~":
            out.append(" ")
        else:
            out.append(ch)
    return r"\text{" + "".join(out) + "}"


def _sum(names: list[str], n_all: int, body: str, all_inputs: bool) -> str:
    """Sum of ``body`` over the kernel's inputs; ``@`` in ``body`` stands for the input index."""
    if len(names) == 1:
        return body.replace("@", _tex_name(names[0]))
    body = body.replace("@", "d")
    if all_inputs and len(names) > 3:
        return r"\sum_{d=1}^{" + str(n_all) + "}" + body
    return r"\sum_{d\in\{" + ",".join(_tex_name(n) for n in names) + r"\}}" + body


def leaf_tex(lf: Leaf, continuous: list[str]) -> str:
    """The definition of one base kernel, with GP+'s log10 parameterization."""
    t, i = lf.token, lf.number
    names = resolve_inputs(t, continuous) or ["x"]
    all_inputs = not t.get("inputs")
    ard = bool(t.get("ard", True)) and len(names) > 1
    linear = t.get("space", "log10") == "linear"
    w = r"\omega_{" + f"{i},@" + "}" if ard else r"\omega_{" + str(i) + "}"
    p = r"\rho_{" + f"{i},@" + "}" if ard else r"\rho_{" + str(i) + "}"
    if linear:  # the stored value is the quantity itself
        w, p = w.replace(r"\omega", r"\theta"), p.replace(r"\rho", "p")
        W, P = w, p
    else:
        W, P = f"10^{{{w}}}", f"10^{{{p}}}"
    diff = "(x_{@} - x'_{@})"
    lhs = f"k_{{{i}}}(\\mathbf{{x}},\\mathbf{{x}}')"
    kind = t["kind"]
    if kind == "gaussian":
        body = (_sum(names, len(continuous), f"{W}\\,{diff}^2", all_inputs) if ard
                else W + _sum(names, len(continuous), f"{diff}^2", all_inputs))
        return f"{lhs} = \\exp\\left(-{body}\\right)"
    if kind == "power_exponential":
        pw = f"{float(t.get('power', 1.5)):g}"
        term = f"\\lvert x_{{@}} - x'_{{@}}\\rvert^{{{pw}}}"
        body = (_sum(names, len(continuous), f"{W}\\,{term}", all_inputs) if ard
                else W + _sum(names, len(continuous), term, all_inputs))
        return f"{lhs} = \\exp\\left(-{body}\\right)"
    if kind == "periodic":
        inner = f"{W}\\,\\sin^2\\!\\left(\\frac{{\\pi\\,{diff}}}{{{P}}}\\right)"
        two = "-2\\cdot " if len(names) == 1 else "-2"
        return f"{lhs} = \\exp\\left({two}{_sum(names, len(continuous), inner, all_inputs)}\\right)"
    if kind == "cosine":
        inner = f"\\cos\\left(\\frac{{2\\pi\\,{diff}}}{{{P}}}\\right)"
        if len(names) == 1:
            return f"{lhs} = " + inner.replace("@", _tex_name(names[0]))
        return f"{lhs} = \\prod_{{d}}" + inner.replace("@", "d")
    if kind == "matern":
        nu = float(t.get("nu", 2.5))
        r2 = (_sum(names, len(continuous), f"{W}\\,{diff}^2", all_inputs) if ard
              else W + _sum(names, len(continuous), f"{diff}^2", all_inputs))
        r = f"r_{{{i}}}"
        poly = {0.5: "", 1.5: f"\\left(1+\\sqrt{{3}}\\,{r}\\right)",
                2.5: f"\\left(1+\\sqrt{{5}}\\,{r}+\\tfrac{{5}}{{3}}{r}^2\\right)"}.get(nu, "")
        c = {0.5: "", 1.5: "\\sqrt{3}\\,", 2.5: "\\sqrt{5}\\,"}.get(nu, "")
        return (f"{lhs} = {poly}\\exp\\left(-{c}{r}\\right),\\quad {r} = \\sqrt{{{r2}}}"
                f"\\quad(\\nu = {nu:g})")
    v = r"v_{" + f"{i},@" + "}" if ard else r"v_{" + str(i) + "}"
    c, a, lv = f"c_{{{i}}}", f"a_{{{i}}}", f"\\ell_{{{i}}}"
    if not linear:
        V, C, A, L = f"10^{{{v}}}", f"10^{{{c}}}", f"10^{{{a}}}", f"10^{{{lv}}}"
    else:
        V, C, A, L = v, c, a, lv
    xx = "x_{@}\\,x'_{@}"
    if kind in ("linear", "polynomial"):
        body = (_sum(names, len(continuous), f"{V}\\,{xx}", all_inputs) if ard
                else V + _sum(names, len(continuous), xx, all_inputs))
        inner = f"{C} + {body}"
        if kind == "linear":
            return f"{lhs} = {inner}"
        return f"{lhs} = \\left({inner}\\right)^{{{int(t.get('degree', 2))}}}"
    if kind == "rational_quadratic":
        r2 = (_sum(names, len(continuous), f"{W}\\,{diff}^2", all_inputs) if ard
              else W + _sum(names, len(continuous), f"{diff}^2", all_inputs))
        return f"{lhs} = \\left(1 + \\frac{{{r2}}}{{2\\,{A}}}\\right)^{{-{A}}}"
    if kind == "constant":
        return f"{lhs} = {L}"
    if kind == "additive_gaussian":
        n = len(names)
        body = f"{W}\\,{diff}^2"
        if n == 1:
            return f"{lhs} = \\exp\\left(-" + body.replace("@", _tex_name(names[0])) + "\\right)"
        return (f"{lhs} = \\frac{{1}}{{{n}}}\\sum_{{d}}\\exp\\left(-"
                + body.replace("@", "d") + "\\right)")
    return f"{lhs} = ?"


def _tex(node: Node, n_scales: int) -> str:
    if isinstance(node, Leaf):
        return f"k_{{{node.number}}}"
    if isinstance(node, Scale):
        s = r"\sigma^2" if n_scales == 1 else f"\\sigma_{{{node.number}}}^2"
        inner = _tex(node.child, n_scales)
        if isinstance(node.child, BinOp) and node.child.op in "+-":
            inner = r"\left(" + inner + r"\right)"
        return s + r"\," + inner
    a, b = _tex(node.left, n_scales), _tex(node.right, n_scales)
    if node.op == "/":
        return r"\frac{" + a + "}{" + b + "}"
    if node.op == "*":
        if _is_sum(node.left):
            a = r"\left(" + a + r"\right)"
        if _is_sum(node.right):
            b = r"\left(" + b + r"\right)"
        return a + r"\cdot " + b
    if node.op == "-" and _is_sum(node.right):
        b = r"\left(" + b + r"\right)"
    return a + (" + " if node.op == "+" else " - ") + b


def _count_scales(node: Node) -> int:
    if isinstance(node, Leaf):
        return 0
    if isinstance(node, Scale):
        return 1 + _count_scales(node.child)
    return _count_scales(node.left) + _count_scales(node.right)


@dataclass
class Equation:
    main: str  # k(x, x') = ...
    definitions: list[str] = field(default_factory=list)  # one line per base kernel, scale, MVMF part
    notes: list[str] = field(default_factory=list)  # plain-text explanations
    model: str = ""  # y = f(x) + eps, f ~ GP(m, k)


def equation(tokens: list[dict], continuous: list[str], categorical: bool = False, source: bool = False,
             z_dim: int = 2, mean: str = "constant", likelihood: str = "log_gaussian", **_ignored) -> Equation:
    """The kernel (and model) written out. Raises ExprError for a malformed expression.

    Output scales are σ² tokens in the expression itself (``spec.kernel.tokens()`` adds one for the simple kernel).
    """
    tree = parse(tokens)
    n_sc = _count_scales(tree)
    body = _tex(tree, n_sc)
    mvmf = categorical or source
    kname = r"k_{\text{cont}}" if mvmf else "k"
    eq = Equation(main=f"{kname}(\\mathbf{{x}},\\mathbf{{x}}') = {body}")
    for lf in leaves(tree):
        eq.definitions.append(leaf_tex(lf, continuous))
    if n_sc:
        s = r"\sigma^2 = 10^{s}" if n_sc == 1 else r"\sigma_j^2 = 10^{s_j}"
        eq.definitions.append(s)
        eq.notes.append("σ² is an output scale (signal variance); GP+ learns s, its log10.")
    lfs = leaves(tree)
    lin = [lf for lf in lfs if lf.token.get("space", "log10") == "linear"]
    log = [lf for lf in lfs if lf.token.get("space", "log10") != "linear"]
    if any(lf.kind in HAS_LENGTHSCALE for lf in log):
        eq.notes.append("ω is the log10 of an inverse squared lengthscale: larger ω, faster change along that input.")
    if any(lf.kind in HAS_PERIOD for lf in log):
        eq.notes.append("ρ is the log10 of the period.")
    if any(lf.kind in ("linear", "polynomial") for lf in log):
        eq.notes.append("v is the log10 of a slope variance and c the log10 of a constant added to the kernel.")
    if any(lf.kind == "rational_quadratic" for lf in log):
        eq.notes.append("a is the log10 of the rational quadratic shape α (large α: close to the Gaussian kernel).")
    if any(lf.kind == "constant" for lf in log):
        eq.notes.append("ℓ is the log10 of the constant kernel's value.")
    if lin:
        eq.notes.append("θ and p are stored as they are (linear space, as in GPyTorch), not as log10 numbers: "
                        + ", ".join(f"k{lf.number}" for lf in lin) + ".")
    if mvmf:
        parts = [r"k_{\text{cont}}(\mathbf{x}_c,\mathbf{x}'_c)"] if continuous else []
        if categorical:
            parts.append(r"k_{\text{cat}}(\mathbf{z}(\mathbf{t}),\mathbf{z}(\mathbf{t}'))")
        if source:
            parts.append(r"k_{\text{src}}(\mathbf{z}(s),\mathbf{z}(s'))")
        eq.definitions.insert(0, r"k(\mathbf{x},\mathbf{x}') = " + r"\cdot ".join(parts))
        eq.notes.append(f"Categorical / source levels are mapped to learned {z_dim}-D latent points z; "
                        "k_cat and k_src are Gaussian kernels on those points (GP+'s MVMF kernel).")
    m = "c" if mean == "constant" else "0"
    noise = r"10^{\eta}" if likelihood == "log_gaussian" else r"\sigma_n^2"
    eq.model = (r"y = f(\mathbf{x}) + \varepsilon,\quad f \sim \mathcal{GP}\big(" + m
                + r",\ k(\mathbf{x},\mathbf{x}')\big),\quad \varepsilon \sim \mathcal{N}(0,\ " + noise + ")")
    return eq


def tex_to_html(tex: str, display: bool = True) -> str:
    """A placeholder the page's bundled KaTeX turns into the typeset equation (see composer.KATEX_HEAD).

    It holds the LaTeX source as text, so something readable shows even before KaTeX has run.
    """
    import html

    src = (r"\displaystyle " if display else "") + tex
    return f'<span class="gp-tex" data-tex="{html.escape(src, quote=True)}">{html.escape(tex)}</span>'


def plain(tokens: list[dict]) -> str:
    """One-line text form, e.g. 'k1 + k2 × k3' (for console messages and code comments)."""
    out, n = [], 0
    for t in tokens:
        if t["t"] == "k":
            n += 1
            out.append(f"k{n}")
        elif t["t"] == "op":
            out.append(OP_SYMBOL[t["v"]])
        elif t["t"] == "s":
            out.append("σ²")
        else:
            out.append(t["t"])
    return " ".join(out).replace("( ", "(").replace(" )", ")")


# ---------------------------------------------------------------------------
# GPplus code (used by codegen; adapter builds the same objects directly)
# ---------------------------------------------------------------------------
def leaf_code(lf: Leaf, continuous: list[str]) -> tuple[str, str]:
    """(constructor call, comment) for one base kernel. active_dims index the continuous inputs."""
    t = lf.token
    names = resolve_inputs(t, continuous)
    args = []
    if t["kind"] == "power_exponential":
        args.append(f"power={float(t.get('power', 1.5))}")
    if t["kind"] == "matern":
        args.append(f"nu={float(t.get('nu', 2.5))}")
    if t["kind"] == "polynomial":
        args.append(f"power={int(t.get('degree', 2))}")
    if t["kind"] in NO_INPUTS:
        args = [a for a in args if not a.startswith("ard_num_dims")]
    if bool(t.get("ard", True)) and len(names) > 1:
        args.append("ard_num_dims=len(cont_cols)" if not t.get("inputs") else f"ard_num_dims={len(names)}")
    if t.get("inputs"):
        args.append(f"active_dims={[continuous.index(n) for n in names]}")
    if t.get("space", "log10") == "linear":
        args.append('space="linear"')
    call = f"gpplus.kernels.{LEAF_KINDS[t['kind']]['cls']}({', '.join(args)})"
    comment = f"{LEAF_KINDS[t['kind']]['label']} on " + (", ".join(names) if t.get("inputs") else "all continuous inputs")
    return call, comment


def code_expr(node: Node, names: dict[int, str]) -> str:
    """Python expression combining the leaf variables (k1, k2, ...) with GPyTorch's + and *."""
    if isinstance(node, Leaf):
        return names[node.number]
    if isinstance(node, Scale):
        return f"gpplus.kernels.LogScaleKernel({code_expr(node.child, names)})"
    a, b = code_expr(node.left, names), code_expr(node.right, names)
    if node.op == "*":
        if _is_sum(node.left):
            a = f"({a})"
        if _is_sum(node.right):
            b = f"({b})"
        return f"{a} * {b}"
    if node.op == "+":
        return f"{a} + {b}"
    raise ValueError("GP+ cannot build a kernel with − or ÷.")


def simple_tokens(kind: str, ard: bool, power: float, output_scale: bool = True, nu: float = 2.5,
                  space: str = "log10", degree: int = 2) -> list[dict]:
    """The single kernel of step 4 as an expression: σ² × kernel (GP+'s LogScaleKernel), or the kernel alone."""
    k = leaf(kind, [], ard, power, nu, space, degree)
    return [dict(SCALE), dict(TIMES), k] if output_scale else [k]


def has_scale(tokens: list[dict]) -> bool:
    return any(t.get("t") == "s" for t in tokens)


def clean(tokens) -> list[dict]:
    """A deep copy keeping only known keys (safe to store in the spec)."""
    out = []
    for t in tokens or []:
        t = copy.deepcopy(t)
        if t.get("t") == "k":
            out.append(leaf(t.get("kind", "gaussian"), t.get("inputs"), t.get("ard", True), t.get("power", 1.5),
                            t.get("nu", 2.5), t.get("space", "log10"), t.get("degree", 2)))
        elif t.get("t") == "op" and t.get("v") in OPS:
            out.append(op(t["v"]))
        elif t.get("t") in ("(", ")", "s"):
            out.append({"t": t["t"]})
    return out
