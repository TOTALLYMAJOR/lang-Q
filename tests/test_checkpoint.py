"""Checkpoint persistence: a paused run survives a full graph rebuild.

This simulates a process restart: run to the human-review interrupt with
one graph instance, throw it away, build a brand-new graph against the
same SQLite file, and resume the same thread to completion.
"""

from agent.graph import build_graph, interrupt_payload, resume_quote, run_config, run_quote, sqlite_checkpointer


def test_interrupted_run_survives_restart(tmp_path):
    db_path = str(tmp_path / "restart.sqlite")

    graph_v1 = build_graph(checkpointer=sqlite_checkpointer(db_path))
    result, config = run_quote(
        graph_v1,
        {"segment": "SMB", "items": [{"product_id": "CRM-CORE", "quantity": 15}],
         "requested_discount_pct": 25.0},
        thread_id="restart-thread",
    )
    assert interrupt_payload(result) is not None

    # "Restart": new graph + new checkpointer connection, same DB file.
    graph_v2 = build_graph(checkpointer=sqlite_checkpointer(db_path))
    snapshot = graph_v2.get_state(run_config("restart-thread"))
    assert snapshot.next == ("human_review",)

    final = resume_quote(
        graph_v2, config,
        {"decision": "override", "discount_pct": 10.0, "reviewer": "restart-test"},
    )
    assert final["status"] == "approved_with_override"
    assert final["pricing"]["net_total"] == 16200.0  # 15 × $1,200 = $18,000 − 10%


def test_completed_run_state_is_checkpointed(tmp_path):
    db_path = str(tmp_path / "done.sqlite")
    graph = build_graph(checkpointer=sqlite_checkpointer(db_path))
    result, _ = run_quote(
        graph,
        {"segment": "SMB", "items": [{"product_id": "CRM-CORE", "quantity": 20}],
         "requested_discount_pct": 5.0},
        thread_id="done-thread",
    )
    assert result["status"] == "approved"

    graph_v2 = build_graph(checkpointer=sqlite_checkpointer(db_path))
    snapshot = graph_v2.get_state(run_config("done-thread"))
    assert snapshot.values["status"] == "approved"
    assert snapshot.next == ()
