import pytest

from src.data import load_splits


@pytest.fixture(scope="session")
def splits():
    """(train, test, production) : générés au premier appel s'ils n'existent pas."""
    return load_splits()


@pytest.fixture(scope="session")
def train_df(splits):
    return splits[0]
