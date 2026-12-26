import re
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from bson import ObjectId
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mongomock_motor import AsyncMongoMockClient

from app.api.endpoints import chat
from app.core.auth import get_current_user
from app.core.db import get_database
from app.services import rag_service
from app.services.rag_service import RagService, chunk_text


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing words are similar. Avoids a model download."""

    def __init__(self):
        self.embedded = []

    def embed(self, texts, batch_size=None):
        for text in texts:
            self.embedded.append(text)
            vector = np.zeros(4096, dtype=np.float32)
            for word in re.findall(r"\w+", text.lower()):
                vector[zlib.crc32(word.encode()) % 4096] += 1
            yield vector


@pytest.fixture
def embedder(monkeypatch):
    fake = FakeEmbedder()
    monkeypatch.setattr(rag_service, "get_embedder", lambda: fake)
    return fake


@pytest.fixture
def db():
    return AsyncMongoMockClient()["test"]


async def add_resume(db, user_id, text):
    await db.profiles.update_one(
        {"user_id": user_id},
        {"$set": {"raw_resume_text": text, "active_resume_version_id": ObjectId()}},
        upsert=True,
    )


async def add_job(db, user_id, title, description, status="discovered"):
    result = await db.jobs.insert_one({
        "user_id": user_id, "job_title": title, "company_name": "Acme",
        "job_description": description, "status": status, "match_score": 70,
    })
    return result.inserted_id


def test_chunks_are_bounded_overlap_and_cover_all_words():
    words = [f"word{i}" for i in range(500)]
    chunks = chunk_text(" ".join(words))
    assert len(chunks) > 1
    assert all(len(c) <= rag_service.CHUNK_CHARS for c in chunks)
    assert {w for c in chunks for w in c.split()} == set(words)
    assert chunks[1].split()[0] in chunks[0].split()


def test_chunking_edge_cases():
    assert chunk_text("  \n ") == []
    assert chunk_text("short") == ["short"]
    unbroken = "x" * 2000
    assert all(len(c) <= rag_service.CHUNK_CHARS for c in chunk_text(unbroken))


async def test_sync_only_embeds_new_content(db, embedder):
    await add_resume(db, "u1", "python developer")
    await add_job(db, "u1", "Backend Engineer", "python apis")
    rag = RagService(db)
    assert await rag.sync_user_index("u1") == 2
    assert await rag.sync_user_index("u1") == 0
    await add_job(db, "u1", "Data Engineer", "spark pipelines")
    assert await rag.sync_user_index("u1") == 1
    assert len(embedder.embedded) == 3


async def test_new_resume_replaces_old_and_archived_jobs_are_dropped(db, embedder):
    await add_resume(db, "u1", "old cobol resume")
    job_id = await add_job(db, "u1", "Backend Engineer", "python apis")
    rag = RagService(db)
    await rag.sync_user_index("u1")
    await add_resume(db, "u1", "new python resume")
    await db.jobs.update_one({"_id": job_id}, {"$set": {"status": "archived"}})
    await rag.sync_user_index("u1")
    assert [c["text"] async for c in db.rag_chunks.find()] == ["new python resume"]


async def test_retrieval_ranks_by_relevance_and_isolates_users(db, embedder):
    await add_resume(db, "u1", "python developer")
    await add_job(db, "u1", "Chef", "cooking pasta kitchen")
    await add_job(db, "u1", "Backend Engineer", "python apis")
    await add_resume(db, "u2", "secret python resume of someone else")
    rag = RagService(db)
    await rag.sync_user_index("u1")
    await rag.sync_user_index("u2")
    results = await rag.retrieve("u1", "python apis engineer")
    assert [r.title for r in results] == ["Your resume", "Backend Engineer at Acme"]
    assert not any("secret" in r.text for r in results)


async def test_job_being_viewed_is_not_repeated(db, embedder):
    await add_job(db, "u1", "Backend Engineer", "python apis")
    rag = RagService(db)
    await rag.sync_user_index("u1")
    current = {"job_title": "Backend Engineer", "company_name": "Acme"}
    assert await rag.retrieve("u1", "python apis", current_job=current) == []


@pytest.fixture
def client(db, monkeypatch):
    """The chat endpoint with Claude replaced by a recorder (client.calls)."""
    calls = []

    class FakeAnthropic:
        def __init__(self, **kwargs):
            self.messages = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(stop_reason="end_turn", content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text="answer"),
            ])

    monkeypatch.setattr(chat.anthropic, "AsyncAnthropic", FakeAnthropic)
    app = FastAPI()
    app.include_router(chat.router, prefix="/chat")
    app.dependency_overrides[get_database] = lambda: db
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id="u1")
    client = TestClient(app)
    client.calls = calls
    return client


async def test_chat_sends_retrieved_context(client, db, embedder):
    await add_resume(db, "u1", "Built payments in Python")
    response = client.post("/chat/", json={
        "message": "What did I do in Python?",
        "conversation_history": [{"role": "assistant", "content": "Hi! How can I help?"}],
    })
    assert response.status_code == 200
    assert response.json()["response"] == "answer"
    assert response.json()["sources"] == ["Your resume"]
    assert "Built payments in Python" in client.calls[0]["system"]
    assert client.calls[0]["messages"] == [
        {"role": "user", "content": "What did I do in Python?"}
    ]


async def test_chat_still_answers_when_retrieval_fails(client, db, monkeypatch):
    def broken():
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(rag_service, "get_embedder", broken)
    await add_resume(db, "u1", "python developer")
    response = client.post("/chat/", json={"message": "hello"})
    assert response.status_code == 200
    assert response.json()["sources"] == []


def test_chat_requires_login(client):
    del client.app.dependency_overrides[get_current_user]
    assert client.post("/chat/", json={"message": "hello"}).status_code == 401
