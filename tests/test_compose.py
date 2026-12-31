import re
from pathlib import Path

import pytest

COMPOSE = Path(__file__).resolve().parent.parent / "docker-compose.yml"


@pytest.mark.skipif(not COMPOSE.exists(), reason="not mounted in the test container")
def test_postgres_is_only_published_on_loopback():
    """The default password is public: the port must not face the network."""
    compose = COMPOSE.read_text()
    published = re.findall(r'^\s*- "([\d.:]*:5432)"', compose, re.MULTILINE)
    assert published and all(p.startswith("127.0.0.1:") for p in published)
