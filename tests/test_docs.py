"""What the project says about itself — the pages' structure, the docstrings' shape,
and the facts restated outside pyproject.

`test_public_api` checks that the documentation *mentions* every public name. This checks
that those statements hold together: a link to a heading that was renamed, a page nothing
leads to, a translation that kept an old snippet, a docstring opened against the house
style, a badge or a CI matrix still repeating a fact pyproject has since changed — exactly
the rot nobody notices by reading.
"""

import ast
import pathlib
import re
import tomllib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
README_PATH = ROOT / "README.md"
README_JA_PATH = ROOT / "README.ja.md"
README = README_PATH.read_text(encoding="utf-8")

# The README is the entrance and `docs/` the reference behind it; `README.ja.md` is the
# same entrance in Japanese, leading to the same reference.
GUIDES = [ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").glob("*.md"))]
PAGES = [README_PATH, README_JA_PATH, *GUIDES]


def project_metadata() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def name(page: pathlib.Path) -> str:
    return page.relative_to(ROOT).as_posix()


def slug(text: str) -> str:
    """GitHub's heading slug: lowercase, strip punctuation, each space -> one hyphen.

    Runs of spaces are NOT collapsed, which is why "Training & Evaluation" becomes
    `training--evaluation` — the removed `&` leaves two spaces behind.
    """
    s = re.sub(r"[^\w\s-]", "", text.strip().lower())
    return s.replace(" ", "-")


def prose(page: pathlib.Path) -> list[tuple[int, str]]:
    """(line_no, line) for every line outside a fenced code block."""
    found: list[tuple[int, str]] = []
    in_fence = False
    for i, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
        elif not in_fence:
            found.append((i, line))
    return found


def code_blocks(page: pathlib.Path) -> list[str]:
    return re.findall(r"^```.*?^```", page.read_text(encoding="utf-8"), re.M | re.S)


def headings(page: pathlib.Path) -> list[tuple[int, int, str]]:
    """(level, line_no, text) for every heading on the page."""
    return [
        (len(m.group(1)), i, m.group(2))
        for i, line in prose(page)
        if (m := re.match(r"^(#{1,6})\s+(.*)$", line))
    ]


def links(page: pathlib.Path) -> list[tuple[int, str]]:
    """(line_no, target) for every Markdown link and every HTML image source on the page."""
    return [
        (i, m.group(1) or m.group(2))
        for i, line in prose(page)
        for m in re.finditer(r"\]\(([^)\s]+)\)|\bsrc(?:set)?=\"([^\"]+)\"", line)
    ]


def slugs(page: pathlib.Path) -> list[str]:
    return [slug(text) for _, _, text in headings(page)]


LOCAL_LINKS = [
    (page, line, target)
    for page in PAGES
    for line, target in links(page)
    if not target.startswith(("http://", "https://"))
]


@pytest.mark.parametrize(
    ("page", "line", "target"), LOCAL_LINKS, ids=lambda v: name(v) if isinstance(v, pathlib.Path) else None
)
def test_every_link_resolves(page, line, target):
    path, _, anchor = target.partition("#")
    destination = (page.parent / path).resolve() if path else page
    where = f"{name(page)}:{line} links to {target}"

    assert destination.is_relative_to(ROOT), f"{where}, which leaves the repository"
    assert destination.exists(), f"{where}, which does not exist"
    if anchor:
        assert anchor in slugs(destination), f"{where}, which is not a heading there"


@pytest.mark.parametrize("page", PAGES, ids=name)
def test_no_two_headings_share_a_slug(page):
    found = slugs(page)
    dupes = {s for s in found if found.count(s) > 1}
    assert not dupes, f"duplicate heading slugs make their anchors ambiguous: {dupes}"


@pytest.mark.parametrize("page", PAGES, ids=name)
def test_the_heading_ladder_never_skips_a_level(page):
    previous = 0
    for level, line, text in headings(page):
        if previous:
            assert level <= previous + 1, f"{name(page)}:{line} jumps to h{level}: {text!r}"
        previous = level


@pytest.mark.parametrize("page", PAGES, ids=name)
def test_there_is_exactly_one_h1(page):
    assert sum(1 for level, _, _ in headings(page) if level == 1) == 1


@pytest.mark.parametrize("entrance", [README_PATH, README_JA_PATH], ids=name)
def test_every_guide_is_one_link_from_the_entrance(entrance):
    """The README no longer holds the reference, so it has to lead to all of it."""
    linked = {target.partition("#")[0] for _, target in links(entrance)}
    missing = [name(guide) for guide in GUIDES if name(guide) not in linked]
    assert not missing, f"{name(entrance)} links to no part of: {missing}"


# ── The Japanese entrance ─────────────────────────────────────────────────────
# A translation is a second copy of every fact on the page, kept by hand. What can be held
# equal mechanically is held equal here — the code, the sections, where each link leads —
# so the only way the two can part is in their prose.


def test_the_japanese_readme_carries_the_same_code():
    assert code_blocks(README_JA_PATH) == code_blocks(README_PATH)


def test_the_japanese_readme_has_the_same_sections():
    def levels(page):
        return [level for level, _, _ in headings(page)]

    assert levels(README_JA_PATH) == levels(README_PATH)


def test_the_japanese_readme_leads_to_the_same_places():
    """Badges, images, guides, and anchors alike — all but the link to the other language."""
    def targets(page):
        return [t for _, t in links(page) if t not in ("README.md", "README.ja.md")]

    assert targets(README_JA_PATH) == targets(README_PATH)


# ── Badges ────────────────────────────────────────────────────────────────────
# The badges are hand-written copies of pyproject's facts — the one duplication a README
# cannot avoid while the package is installed from git rather than PyPI. Pinned here, so a
# release that bumps the version cannot quietly leave the badge behind.


def test_the_version_badge_matches_pyproject():
    version = project_metadata()["version"]
    assert f"version-{version}-" in README, f"the version badge does not say {version}"


def test_the_pinned_install_example_matches_pyproject():
    """The badge is not the only place a version is written out by hand."""
    version = project_metadata()["version"]
    assert f"@v{version}\n" in README, f"the pinned install example does not say v{version}"


def test_the_python_badge_matches_requires_python():
    minimum = project_metadata()["requires-python"].lstrip(">=")
    # %E2%89%A5 is the "≥" the shield renders.
    assert f"python-%E2%89%A5{minimum}-" in README, f"the Python badge does not say ≥{minimum}"


def test_the_pytorch_badge_matches_the_torch_dependency():
    torch = next(d for d in project_metadata()["dependencies"] if d.startswith("torch"))
    minimum = torch.split(">=")[1]
    assert f"pytorch-%E2%89%A5{minimum}-" in README, f"the PyTorch badge does not say ≥{minimum}"


# ── CI ────────────────────────────────────────────────────────────────────────
# The workflow's matrix is the same kind of hand-written copy as the badges above: the
# classifiers promise which Python versions this package runs on, and the matrix is what
# would find out. A version added to one and not the other makes the promise untested.

PYTHON_CLASSIFIER = "Programming Language :: Python :: "


def test_the_ci_matrix_matches_the_python_classifiers():
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    matrix = re.search(r"python-version: \[(.*)\]", workflow)
    assert matrix, "the CI workflow declares no python-version matrix"

    tested = {v.strip().strip('"') for v in matrix.group(1).split(",")}
    classified = {
        c.removeprefix(PYTHON_CLASSIFIER)
        for c in project_metadata()["classifiers"]
        if c.startswith(PYTHON_CLASSIFIER)
    }
    # `:: 3` names the family, not a version anything could be run on.
    promised = {v for v in classified if "." in v}
    assert tested == promised, f"CI tests {sorted(tested)} but pyproject promises {sorted(promised)}"


# ── Counted facts ─────────────────────────────────────────────────────────────
# A name that goes stale takes something with it — an import fails, a link 404s. A
# *count* takes nothing: add a hook and the sentence claiming there are fourteen simply
# becomes untrue, in every file that says it, with everything still passing.

# Where the hook count is stated, and how each file words it.
HOOK_COUNTS = [
    (README_PATH, r"(\d+) hook points"),
    (README_JA_PATH, r"(\d+) 個のフック"),
    # pyproject explains its B027 ignore by the count.
    (ROOT / "pyproject.toml", r"The (\d+) lifecycle hooks"),
]


def lifecycle_hooks() -> list[str]:
    """The `on_*` methods a subclass may override, read from the class rather than counted
    by hand."""
    source = (ROOT / "train4all" / "_trainer" / "base.py").read_text(encoding="utf-8")
    trainer = next(
        n for n in ast.parse(source).body
        if isinstance(n, ast.ClassDef) and n.name == "BaseTrainer"
    )
    return [
        n.name for n in trainer.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("on_")
    ]


@pytest.mark.parametrize(("path", "pattern"), HOOK_COUNTS, ids=[name(p) for p, _ in HOOK_COUNTS])
def test_every_stated_hook_count_matches_the_class(path, pattern):
    hooks = len(lifecycle_hooks())
    stated = re.search(pattern, path.read_text(encoding="utf-8"))
    assert stated, f"{name(path)} no longer says how many hooks there are"
    assert int(stated.group(1)) == hooks, f"{name(path)} miscounts the hooks — there are {hooks}"


# ── Docstrings ────────────────────────────────────────────────────────────────
# Two openings coexist in this project, and the choice between them is not free:
# `"""Summary…` while the docstring is one unbroken run of prose, `"""` alone on its line
# once that summary is merely the first of several parts. Nothing but habit had held the
# distinction across every docstring here, and habit is what a newcomer cannot read.

DEFINITION = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
SECTION = re.compile(r"^[ \t]*(?:Args|Attributes|Raises|Returns|Yields):[ \t]*$", re.M)
BULLET = re.compile(r"^[ \t]*[-*][ \t]", re.M)
HEADING_RULE = re.compile(r"^[ \t]*─{3,}[ \t]*$", re.M)


def docstring_literal(node: ast.AST) -> tuple[ast.Constant, str] | None:
    """The node a definition opens with and the text it carries, or None when it opens
    with something other than a string."""
    if not isinstance(node, DEFINITION) or not node.body:
        return None
    first = node.body[0]
    if not isinstance(first, ast.Expr) or not isinstance(first.value, ast.Constant):
        return None
    # The text travels back with the node: an `ast.Constant` holds any literal, so
    # the caller would have to re-establish that this one is a string.
    text = first.value.value
    return (first.value, text) if isinstance(text, str) else None


def carries_structure(text: str) -> bool:
    """Whether a docstring holds more than prose: a section block, a bullet, a ruled heading."""
    return bool(SECTION.search(text) or BULLET.search(text) or HEADING_RULE.search(text))


def docstrings() -> list[tuple[str, bool, bool]]:
    """(location, opens on its own line, carries structure) for every docstring in the project."""
    found: list[tuple[str, bool, bool]] = []
    for path in sorted(p for d in ("train4all", "tests") for p in (ROOT / d).rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if (opening := docstring_literal(node)) is None:
                continue
            literal, text = opening
            raw = ast.get_source_segment(source, literal) or ""
            after_quotes = raw.partition('"""')[2] or raw.partition("'''")[2]
            found.append((
                f"{path.relative_to(ROOT).as_posix()}:{literal.lineno}",
                after_quotes.startswith("\n"),
                carries_structure(text),
            ))
    return found


@pytest.mark.parametrize(("location", "own_line", "structured"), docstrings())
def test_every_docstring_opens_the_way_its_shape_asks(location, own_line, structured):
    if structured:
        assert own_line, (
            f"{location}: a section block, a bullet list, or a ruled heading leaves the summary "
            f'one part among several — drop it below the opening """'
        )
    else:
        assert not own_line, (
            f'{location}: unbroken prose runs on from its summary — keep it on the opening """'
        )
