"""Audit log filtering against a real Postgres: email filter (live and deleted users) and counts."""

from __future__ import annotations

import uuid

import pytest
from alembic import command
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from tests.migrations.conftest import run_async
from ttllm.models.audit import AuditLog
from ttllm.models.user import User
from ttllm.services import audit_service

pytestmark = pytest.mark.migrations


def _log(user_id, email):
    return AuditLog(
        user_id=user_id, user_email=email, model_id=uuid.uuid4(), model_name="m", request_id=uuid.uuid4()
    )


def test_email_filter_live_deleted_and_case_insensitive(alembic_cfg, fresh_db_url):
    command.upgrade(alembic_cfg, "head")

    async def scenario():
        engine = create_async_engine(fresh_db_url)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        try:
            live = User(id=uuid.uuid4(), name="Live", email="Danny.Smith@Example.com")
            gone_id = uuid.uuid4()  # a deleted user: audit rows remain, no users row
            async with sessions() as s:
                s.add(live)
                s.add_all([_log(live.id, live.email) for _ in range(3)])
                s.add_all([_log(gone_id, "gone@example.com") for _ in range(2)])
                s.add(_log(uuid.uuid4(), "other@example.com"))
                await s.commit()

            async with sessions() as s:
                logs, total = await audit_service.get_audit_logs(s, user_email="danny.smith@example.com")
                assert total == 3 and {l.user_id for l in logs} == {live.id}

                logs, total = await audit_service.get_audit_logs(s, user_email=" GONE@example.com ")
                assert total == 2 and {l.user_id for l in logs} == {gone_id}

                assert (await audit_service.get_audit_logs(s, user_email="nobody@example.com"))[1] == 0

                logs, total = await audit_service.get_audit_logs(s, limit=2)
                assert total == 6 and len(logs) == 2
        finally:
            await engine.dispose()

    run_async(scenario())
