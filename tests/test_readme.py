import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def first_table_after(text: str, heading: str) -> list[str]:
    lines = text[text.index(heading) :].splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("|"))
    end = next((i for i in range(start, len(lines)) if not lines[i].startswith("|")), len(lines))
    return lines[start:end]


def test_readme_jct_table_is_the_generated_one() -> None:
    # The README copies this table by hand; rerunning the sweep or cs plots must not leave it
    # showing old numbers.
    generated = (ROOT / "results" / "sweep_results.md").read_text(encoding="utf-8")
    assert first_table_after(README, "### Mean job completion time (s)") == first_table_after(
        generated, "## Mean job completion time (s)"
    )


def test_readme_steps_match_make_reproduce() -> None:
    # The README says make reproduce runs its listed steps in order, except the tests.
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    listed = re.findall(r"^make (\w+)", README, flags=re.MULTILINE)
    targets = re.findall(r"^(\w+):", makefile, flags=re.MULTILINE)
    recipe = makefile[makefile.index("\nreproduce:") :]
    assert set(listed) <= set(targets)
    assert re.findall(r"\$\(MAKE\) (\w+)", recipe) == [step for step in listed if step != "test"]


def test_every_local_link_in_the_readme_exists() -> None:
    targets = re.findall(r"\]\(([^)\s]+)\)", README)
    local = [target for target in targets if not target.startswith(("http://", "https://"))]
    assert local
    for target in local:
        assert (ROOT / target).exists(), target
