import sqlite3

import pytest

from aurora.db import NotFound, Store


def _conv(store: Store, owner: str = "owner-aaaa1"):
    return store.create_conversation(owner, "system prompt text", "v1")


def test_create_get_list_owner_scoped(store):
    a = _conv(store, "owner-aaaa1")
    b = _conv(store, "owner-bbbb1")
    assert store.get_conversation(a.id, "owner-aaaa1").title == "New chat"
    assert [c.id for c in store.list_conversations("owner-aaaa1")] == [a.id]
    with pytest.raises(NotFound):
        store.get_conversation(b.id, "owner-aaaa1")


def test_system_prompt_snapshotted(store):
    c = _conv(store)
    assert store.get_conversation(c.id, c.owner).system_prompt == "system prompt text"


def test_append_and_read_messages_in_order(store):
    c = _conv(store)
    ids = store.append_messages(c.id, [
        {"turn_id": "t1", "role": "user", "kind": "chat", "content": [{"type": "text", "text": "hi"}]},
        {"turn_id": "t1", "role": "assistant", "kind": "chat", "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": "hello"}],
         "stop_reason": "end_turn", "model": "claude-fable-5-1", "usage": {"input_tokens": 10, "output_tokens": 5}},
    ])
    assert len(ids) == 2 and ids[0] < ids[1]
    rows = store.messages(c.id)
    assert [r.role for r in rows] == ["user", "assistant"]
    assert rows[1].content[0] == {"type": "thinking", "thinking": "", "signature": "s"}  # stored verbatim
    assert rows[1].usage == {"input_tokens": 10, "output_tokens": 5}


def test_messages_are_append_only(store):
    c = _conv(store)
    [mid] = store.append_messages(c.id, [{"turn_id": "t", "role": "user", "kind": "chat", "content": "x"}])
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        with store._lock:
            store._conn.execute("UPDATE messages SET content='\"y\"' WHERE id=?", (mid,))


def test_append_is_atomic(store):
    c = _conv(store)
    with pytest.raises(sqlite3.IntegrityError):
        store.append_messages(c.id, [
            {"turn_id": "t", "role": "user", "kind": "chat", "content": "ok"},
            {"turn_id": "t", "role": "robot", "kind": "chat", "content": "bad role"},
        ])
    assert store.messages(c.id) == []


def test_delete_cascades(store):
    c = _conv(store)
    [uid, aid] = store.append_messages(c.id, [
        {"turn_id": "t", "role": "user", "kind": "chat", "content": "q"},
        {"turn_id": "t", "role": "assistant", "kind": "chat", "content": "a"},
    ])
    store.set_feedback(aid, c.owner, 1, None)
    assert store.delete_conversation(c.id, c.owner)
    assert store.messages(c.id) == []
    assert store.feedback_counts() == {"up": 0, "down": 0}
    assert not store.delete_conversation(c.id, c.owner)


def test_feedback_upsert_and_validation(store):
    c = _conv(store)
    [uid, aid] = store.append_messages(c.id, [
        {"turn_id": "t", "role": "user", "kind": "chat", "content": "q"},
        {"turn_id": "t", "role": "assistant", "kind": "chat", "content": "a"},
    ])
    store.set_feedback(aid, c.owner, 1, "great")
    store.set_feedback(aid, c.owner, -1, "changed my mind")
    assert store.feedback_counts() == {"up": 0, "down": 1}
    assert store.messages(c.id)[1].feedback == -1
    with pytest.raises(NotFound):
        store.set_feedback(uid, c.owner, 1, None)  # user messages can't be rated
    with pytest.raises(NotFound):
        store.set_feedback(aid, "someone-else", 1, None)  # other owners can't rate


def test_title_update(store):
    c = _conv(store)
    store.set_title(c.id, c.owner, "Billing question", True)
    got = store.get_conversation(c.id, c.owner)
    assert got.title == "Billing question" and got.title_generated


def test_persistence_survives_reopen(tmp_path):
    path = tmp_path / "re.db"
    s1 = Store(path)
    c = s1.create_conversation("owner-aaaa1", "p", "v")
    s1.append_messages(c.id, [{"turn_id": "t", "role": "user", "kind": "chat", "content": "persist me"}])
    s1.close()
    s2 = Store(path)
    assert s2.messages(c.id)[0].content == "persist me"
    s2.close()
