import os

# Settings are read at import time, so provide test values before importing the app
os.environ.update(
    SECRET_KEY="test", MONGO_CONNECTION_STRING="mongodb://test", MONGO_DATABASE_NAME="test",
    REDIS_URL="", AI_PROVIDER="gemini", GEMINI_API_KEY="test-key",
)

# mongomock does not know the `sort` argument that newer pymongo passes to bulk updates
from mongomock.collection import BulkOperationBuilder  # noqa: E402

_add_update = BulkOperationBuilder.add_update


def _add_update_without_sort(self, *args, sort=None, **kwargs):
    return _add_update(self, *args, **kwargs)


BulkOperationBuilder.add_update = _add_update_without_sort
