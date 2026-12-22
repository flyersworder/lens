"""How to install a missing optional extra."""


def install_hint(extra: str) -> str:
    """Tell the user how to install ``extra``.

    A clone gets ``--all-extras`` because ``uv sync --extra X`` uninstalls every
    extra it doesn't name. Escape the result before printing it with Rich, which
    would otherwise read ``[extra]`` as a style tag and drop it.
    """
    return (
        f'Install it with: pip install "lens-research[{extra}]" '
        "(in a clone of the repo: uv sync --all-extras --dev)."
    )
