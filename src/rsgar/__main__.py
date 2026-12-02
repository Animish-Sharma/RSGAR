"""``python -m rsgar photo.jpg`` does the same as the ``rsgar`` command."""
from .cli import main

raise SystemExit(main())
