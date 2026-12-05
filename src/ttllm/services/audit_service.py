"""Audit log writing."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ttllm.config import settings
from ttllm.models.audit import AuditLog, AuditLogBody
from ttllm.models.user import User


async def log_request(
    db: AsyncSession,
    user_id: uuid.UUID,
    model_id: uuid.UUID,
    request_id: uuid.UUID,
    input_tokens: int,
    output_tokens: int,
    *,
    model_name: str,
    model_snapshot: dict,
    user_email: str,
    user_snapshot: dict,
    total_cost: str | None = None,
    latency_ms: int = 0,
    status_code: int = 200,
    error_message: str | None = None,
    metadata_json: dict | None = None,
    provider_metadata: dict | None = None,
    request_body: dict | None = None,
    response_body: dict | None = None,
    log_bodies: bool | None = None,
    commit: bool = True,
) -> AuditLog:
    """Write an audit log entry. Optionally includes request/response bodies.

    ``model_name``/``user_email`` (searchable) and ``model_snapshot``/``user_snapshot``
    (full point-in-time dump) are captured by the caller at request time, so this row
    stays a self-contained, accurate historical record even if the model or user is
    later renamed or deleted — ``model_id``/``user_id`` carry no FK and are kept only
    for convenience joins against currently-live rows.

    ``commit=False`` leaves the transaction open, so the caller can write related rows
    (quota settlement) atomically with the audit row.
    """
    audit = AuditLog(
        user_id=user_id,
        user_email=user_email,
        user_snapshot=user_snapshot,
        model_id=model_id,
        model_name=model_name,
        model_snapshot=model_snapshot,
        request_id=request_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_cost=total_cost,
        latency_ms=latency_ms,
        status_code=status_code,
        error_message=error_message,
        metadata_json=metadata_json,
        provider_metadata=provider_metadata,
    )
    db.add(audit)
    await db.flush()

    # Write bodies if enabled globally or per-request
    should_log_bodies = log_bodies if log_bodies is not None else settings.engine.log_request_bodies
    if should_log_bodies and (request_body or response_body):
        body = AuditLogBody(
            audit_log_id=audit.id,
            request_body=request_body,
            response_body=response_body,
        )
        db.add(body)

    if commit:
        await db.commit()
    return audit


async def get_audit_logs(
    db: AsyncSession,
    user_id: uuid.UUID | None = None,
    model_id: uuid.UUID | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    offset: int = 0,
    limit: int = 50,
    request_id: uuid.UUID | None = None,
    user_email: str | None = None,
) -> tuple[list[AuditLog], int]:
    """Query audit logs with optional filters.

    ``user_email`` matches case-insensitively. A live user with that email is filtered by
    id (indexed); otherwise, e.g. for a deleted user, by the email snapshot on each row.
    """
    query = select(AuditLog)
    count_query = select(func.count()).select_from(AuditLog)

    if user_email:
        email = user_email.strip().lower()
        live_id = (
            await db.execute(select(User.id).where(func.lower(User.email) == email))
        ).scalar_one_or_none()
        if live_id is not None:
            query = query.where(AuditLog.user_id == live_id)
            count_query = count_query.where(AuditLog.user_id == live_id)
        else:
            query = query.where(func.lower(AuditLog.user_email) == email)
            count_query = count_query.where(func.lower(AuditLog.user_email) == email)

    if request_id:
        query = query.where(AuditLog.request_id == request_id)
        count_query = count_query.where(AuditLog.request_id == request_id)

    if user_id:
        query = query.where(AuditLog.user_id == user_id)
        count_query = count_query.where(AuditLog.user_id == user_id)
    if model_id:
        query = query.where(AuditLog.model_id == model_id)
        count_query = count_query.where(AuditLog.model_id == model_id)
    if since:
        query = query.where(AuditLog.created_at >= since)
        count_query = count_query.where(AuditLog.created_at >= since)
    if until:
        query = query.where(AuditLog.created_at <= until)
        count_query = count_query.where(AuditLog.created_at <= until)

    total = (await db.execute(count_query)).scalar_one()

    query = query.offset(offset).limit(limit).order_by(AuditLog.created_at.desc())
    result = await db.execute(query)
    return list(result.scalars().all()), total


async def get_audit_log_body(
    db: AsyncSession,
    audit_log_id: uuid.UUID,
) -> AuditLogBody | None:
    result = await db.execute(
        select(AuditLogBody).where(AuditLogBody.audit_log_id == audit_log_id)
    )
    return result.scalar_one_or_none()
