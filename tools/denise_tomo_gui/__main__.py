"""``python -m tools.denise_tomo_gui [project folder]``"""

from __future__ import annotations

import sys


def main(argv: list[str]) -> int:
    if len(argv) > 1 or argv[:1] in (["-h"], ["--help"]):
        print("Usage: python -m tools.denise_tomo_gui [project folder]", file=sys.stderr)
        return 2
    try:
        from PySide6.QtWidgets import QApplication

        from .window import Window
    except ImportError as error:
        print(f"The window needs PySide6 and matplotlib ({error.name} is missing). Without a window: python -m tools.denise_tomo",
              file=sys.stderr)
        return 2
    from .project import Project
    from .widgets import ERRORS, message_of
    app = QApplication(sys.argv[:1])
    try:
        window = Window(Project(argv[0]) if argv else None)
    except ERRORS as error:
        print(f"The project cannot be opened: {message_of(error)}", file=sys.stderr)
        return 2
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
