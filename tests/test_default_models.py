import re

from conftest import PUBLISHED_DEFAULT_MODELS


def test_default_models_pin_a_full_commit_sha_of_the_models_repo():
    assert PUBLISHED_DEFAULT_MODELS
    for repo, revision in PUBLISHED_DEFAULT_MODELS:
        assert repo == "TigreGotico/tugatagger-models"
        assert re.fullmatch(r"[0-9a-f]{40}", revision)
