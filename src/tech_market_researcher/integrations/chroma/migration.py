"""Embeddings model migration for Chroma collections.

Chroma has no in-place re-embedding, so a migration re-embeds the collection's records into a
temporary collection and swaps it in under the same name. Chroma also has no locking primitive,
so the migration coordinates through collection metadata (an in-progress marker carrying a
per-run id on the live collection, a parked old collection), and every crash leaves the system
in a state the next run can resume from. See the "Embeddings model migration" section of documentation/design.md.

Imported by the collection module but not the other way around, so the package's dependency
graph stays acyclic; shared building blocks live in the common module.
"""

import asyncio
import logging
import uuid
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Any, cast

from chromadb import AsyncClientAPI
from chromadb.api import AsyncServerAPI
from chromadb.api.models.AsyncCollection import AsyncCollection
from chromadb.errors import NotFoundError
from pydantic import BaseModel, ConfigDict

from tech_market_researcher.core.common import BasePydanticModel
from tech_market_researcher.core.configuration import ModelConnectionDetails
from tech_market_researcher.integrations.chroma._core import get_collection_by_id, safe_delete, upsert_records
from tech_market_researcher.integrations.chroma.common import (
    EMBEDDINGS_MODEL_NAME_METADATA_KEY,
    ChromaDocument,
    EmbeddingModelMismatchBehavior,
    build_embedding_function,
)
from tech_market_researcher.integrations.chroma.errors import (
    CollectionGoneError,
    CollectionMigrationAbortedError,
    CollectionMigrationInProgressError,
    EmbeddingsModelMismatchError,
)

logger = logging.getLogger(__name__)

# An ISO-8601 timestamp in UTC, as stored in collection metadata.
IsoUtcTimestamp = str

MIGRATION_IN_PROGRESS_METADATA_KEY = "_migrating"
# Records when the migration attempt began; static (never re-stamped by the lease heartbeat),
# preserved across resumes, and cleared with the rest of the bookkeeping keys at the end.
MIGRATION_STARTED_AT_METADATA_KEY = "_migrating_started_at"
MIGRATION_LAST_SEEN_AT_METADATA_KEY = "_migrating_last_seen_at"
MIGRATION_TEMP_FOR_METADATA_KEY = "_migration_temp_for"
# Identifies the run that stamped the markers, so a failing run only strips markers it owns.
MIGRATION_RUN_ID_METADATA_KEY = "_migrating_run_id"
MIGRATION_SOURCE_NAME_SUFFIX = "__migrating-source"
MIGRATION_TEMP_NAME_PREFIX = "__migrating-"

# Collection metadata keys written by the migration itself (never carried over to the final collection).
_MIGRATION_METADATA_KEYS = (
    MIGRATION_IN_PROGRESS_METADATA_KEY,
    MIGRATION_STARTED_AT_METADATA_KEY,
    MIGRATION_LAST_SEEN_AT_METADATA_KEY,
    MIGRATION_TEMP_FOR_METADATA_KEY,
    MIGRATION_RUN_ID_METADATA_KEY,
)

# A migration marker older than this is considered stale (crashed migration) and is cleared.
MIGRATION_LEASE_PERIOD = timedelta(hours=24)
# How often a running migration re-stamps its last-seen timestamp; must stay well below the lease.
MIGRATION_LEASE_RENEWAL_INTERVAL = timedelta(minutes=30)
MIGRATION_COPY_BATCH_SIZE = 512


class MigrateIfNeededParams(BasePydanticModel):
    """Parameters for migrate_if_needed: the desired embeddings model and how to reconcile a mismatch."""

    name: str
    embeddings_model: ModelConnectionDetails
    mismatch_behavior: EmbeddingModelMismatchBehavior
    additional_metadata: Mapping[str, str] | None = None


class CollectionStatus(StrEnum):
    """A collection's status with respect to embeddings model migration."""

    # The collection needs no action.
    AVAILABLE = "available"
    # A migration is live; block writes and duplicate migrations.
    MIGRATING = "migrating"
    # A crashed migration must be resumed (or reported to the caller).
    PENDING_REPAIR = "pending_repair"
    # The live collection no longer exists on the server.
    ABSENT = "absent"


class CollectionStatusResult(BaseModel):
    """A collection's migration status, plus the freshly fetched live collection (None if it is gone)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: CollectionStatus
    collection: AsyncCollection | None = None


def _migration_source_name(name: str) -> str:
    """Name the old collection is parked under while its embedding migration runs."""
    return f"{name}{MIGRATION_SOURCE_NAME_SUFFIX}"


def is_migration_stale(last_seen: str | None) -> bool:
    """Whether the migration marker's last-seen timestamp is older than the lease, or missing/unparseable."""
    if last_seen is None:
        return True
    try:
        seen = datetime.fromisoformat(last_seen)
    except ValueError:
        return True
    if seen.tzinfo is None:
        seen = seen.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - seen > MIGRATION_LEASE_PERIOD


async def get_parked_source(client: AsyncClientAPI | AsyncServerAPI, name: str) -> AsyncCollection | None:
    """Return the old collection parked by a crashed migration of `name`, if any."""
    try:
        return cast(AsyncCollection, await client.get_collection(name=_migration_source_name(name)))
    except NotFoundError:
        return None


def get_metadata_value(collection: AsyncCollection | None, key: str) -> Any:
    """Return the value stored under `key` in the collection's metadata, or None if absent."""
    return (collection.metadata or {}).get(key) if collection is not None else None


async def get_collection_status(
    client: AsyncClientAPI | AsyncServerAPI,
    collection: AsyncCollection | None,
    name: str,
) -> CollectionStatusResult:
    """Report the collection's migration status, clearing the stale marker of a crashed migration on the way.

    Returns a result object carrying the status together with the freshly fetched live collection
    (None if it no longer exists), so callers can read metadata without a second fetch.
    """
    # Re-fetch the live collection by id, since the object's metadata is cached by Chroma.
    live = await get_collection_by_id(client, collection.id) if collection is not None else None
    if live is None:
        # No live collection: a parked leftover means a crashed migration must be repaired, otherwise it is gone.
        status = CollectionStatus.PENDING_REPAIR if await get_parked_source(client, name) else CollectionStatus.ABSENT
        return CollectionStatusResult(status=status)
    if get_metadata_value(live, MIGRATION_IN_PROGRESS_METADATA_KEY):
        last_seen_at = get_metadata_value(live, MIGRATION_LAST_SEEN_AT_METADATA_KEY)
        if not is_migration_stale(last_seen_at):
            return CollectionStatusResult(status=CollectionStatus.MIGRATING, collection=live)
        # A stale marker is from a crashed migration; clear it (logged) so it never reports as
        # in-progress. Re-fetch first: modify replaces the whole metadata, so clearing off the
        # read above could clobber a fresh marker stamped in the meantime.
        fresh = await get_collection_by_id(client, live.id)
        if fresh is not None and get_metadata_value(fresh, MIGRATION_IN_PROGRESS_METADATA_KEY):
            fresh_last_seen_at = get_metadata_value(fresh, MIGRATION_LAST_SEEN_AT_METADATA_KEY)
            if not is_migration_stale(fresh_last_seen_at):
                return CollectionStatusResult(status=CollectionStatus.MIGRATING, collection=fresh)
            logger.warning(
                "Clearing stale migration marker on collection '%s' (last seen %s)", fresh.name, fresh_last_seen_at
            )
            await _remove_migration_metadata(fresh)
            live = fresh
    parked = await get_parked_source(client, name)
    if parked is None:
        return CollectionStatusResult(status=CollectionStatus.AVAILABLE, collection=live)
    # A fresh timestamp on the parked collection means a migration is currently running against it.
    if not is_migration_stale(get_metadata_value(parked, MIGRATION_LAST_SEEN_AT_METADATA_KEY)):
        return CollectionStatusResult(status=CollectionStatus.MIGRATING, collection=live)
    return CollectionStatusResult(status=CollectionStatus.PENDING_REPAIR, collection=live)


async def assert_not_migrating(client: AsyncClientAPI, collection: AsyncCollection) -> None:
    """Refuse writes while the collection's embedding migration is in progress.

    Runs the same status check as collection resolution: a fresh marker on the live or the parked
    collection blocks the write (the parked probe covers the window between parking and the
    resume's marker on the live collection), a stale marker never blocks (it is cleared as a side
    effect of the check), and a collection that is gone passes the check (the write itself then
    fails with a not-found error the agent can retry).
    """
    result = await get_collection_status(client, collection, collection.name)
    if result.status is CollectionStatus.MIGRATING:
        raise CollectionMigrationInProgressError(
            f"collection '{collection.name}' is in the middle of an embedding model migration; retry once it finishes"
        )


async def _remove_migration_metadata(collection: AsyncCollection | None) -> None:
    """Remove the migration bookkeeping keys from the collection's metadata, if present.

    modify() replaces the whole metadata, so the full dict minus the bookkeeping keys is sent;
    the keys are dropped rather than set to false, so no marker residue is left behind.
    """
    if collection is None:
        return
    metadata = collection.metadata or {}
    stripped = {k: v for k, v in metadata.items() if k not in _MIGRATION_METADATA_KEYS}
    if stripped != metadata:
        await collection.modify(metadata=stripped)


async def _strip_markers_if_owned(client: AsyncClientAPI, collection_id: uuid.UUID, run_id: str) -> None:
    """Remove the migration bookkeeping keys from a collection, but only if this run stamped them.

    Markers carry a per-run id: stripping unconditionally would erase the in-progress markers of
    a concurrent migration (whose failing cleanup runs on the same collections), unblocking
    writers mid-migration. Removing the last-seen timestamp entirely also keeps a fresh leftover
    from wedging the collection until the lease expires.
    """
    live = await get_collection_by_id(client, collection_id)
    if live is None:
        return
    if get_metadata_value(live, MIGRATION_RUN_ID_METADATA_KEY) != run_id:
        return
    await _remove_migration_metadata(live)


async def _cleanup_stale_temp_collections(client: AsyncClientAPI, source_id: uuid.UUID, stale_only: bool) -> None:
    """Delete orphan temp collections left by earlier migrations of the given collection.

    With stale_only, only temps whose timestamp expired the lease are deleted, since a fresh one
    may belong to a migration running right now. A resume passes stale_only=False: it only runs
    when the previous run's marker is lease-expired, so its temp is orphaned regardless of its
    timestamp (and after the resume the final collection has a new id, so the orphan would
    otherwise never be cleaned up).
    """
    for candidate in await client.list_collections():
        if get_metadata_value(candidate, MIGRATION_TEMP_FOR_METADATA_KEY) != str(source_id):
            continue
        if stale_only and not is_migration_stale(get_metadata_value(candidate, MIGRATION_LAST_SEEN_AT_METADATA_KEY)):
            continue
        logger.info("Deleting orphaned migration temp collection '%s'", candidate.name)
        await client.delete_collection(candidate.name)


async def _get_record_ids(collection: AsyncCollection) -> set[str]:
    """Return the ids of every record in the collection."""
    return set((await collection.get(include=[]))["ids"])


async def _reembed_into(source: AsyncCollection, temp: AsyncCollection) -> set[str]:
    """Re-embed every record of `source` into `temp` (upsert, idempotent). Returns the ids copied.

    Records without a document are re-embedded as empty documents, and metadata values that are
    not plain scalars (lists, sparse vectors) are dropped; both are logged, as they change what
    the record contains in `temp`.
    """
    ids = sorted(await _get_record_ids(source))
    records_without_document = 0
    dropped_metadata_keys = 0
    for start in range(0, len(ids), MIGRATION_COPY_BATCH_SIZE):
        chunk = ids[start : start + MIGRATION_COPY_BATCH_SIZE]
        records = await source.get(ids=chunk)
        documents: list[ChromaDocument] = []
        for record_id, document, metadata in zip(
            records["ids"] or [], records["documents"] or [], records["metadatas"] or []
        ):
            if document is None:
                logger.warning(
                    "Collection '%s': record %s has no document and is re-embedded as an empty document",
                    source.name,
                    record_id,
                )
                records_without_document += 1
            # Keep only plain scalar values; the rest (lists, sparse vectors) is not a supported
            # metadata value and would fail the upsert anyway.
            kept = {k: v for k, v in (metadata or {}).items() if isinstance(v, (str, int, float, bool))}
            dropped_metadata_keys += len(metadata or {}) - len(kept)
            documents.append(
                ChromaDocument(
                    id=record_id,
                    document=document or "",
                    metadata=kept,
                )
            )
        await upsert_records(temp, documents)
    if records_without_document:
        logger.warning(
            "Collection '%s': %d record(s) have no document and are re-embedded as empty documents",
            source.name,
            records_without_document,
        )
    if dropped_metadata_keys:
        logger.warning(
            "Collection '%s': %d metadata value(s) were not plain scalars and are dropped from the migrated records",
            source.name,
            dropped_metadata_keys,
        )
    return set(ids)


async def _copy_records(source: AsyncCollection, temp: AsyncCollection, name: str) -> set[str]:
    """Re-embed the source into the temp collection, retrying once if the source changed mid-copy.

    Returns the record ids the last copy moved. Raises if the source keeps changing, or if the
    temp collection's record count does not match the copy after the retry (e.g. a concurrent
    migration writing into the same temp).
    """
    before = await source.count()
    copied = await _reembed_into(source, temp)
    if len(copied) != before or await temp.count() != len(copied):
        logger.warning("Collection '%s' changed during the migration copy; re-copying", name)
        copied = await _reembed_into(source, temp)
        if len(copied) != before or await source.count() != before or await temp.count() != len(copied):
            raise CollectionMigrationAbortedError(
                f"collection '{name}' kept changing during migration; retry the migration"
            )
    return copied


async def _absorb_parked_delta(
    parked: AsyncCollection, temp: AsyncCollection, copied_ids: set[str], merged_ids: set[str]
) -> None:
    """Reconcile the parked collection's changes since the copy into the temp collection.

    A writer that passed the migration check before the marker was stamped can land its write,
    or its delete, after the copy; the parked collection is deleted right after this, so gains
    would otherwise be silently discarded and deletes would otherwise resurrect from the temp.
    Aborts if the collection changes *during* the reconciliation; the next run then resumes from
    the parked collection, which still holds the records.

    Runs after the replacement has taken the real name, so a writer resolving the collection in
    that window writes into the migrated collection: if the parked collection gained records,
    the re-embed can overwrite such a newer write to an existing record id, or resurrect a record
    such a writer deleted.
    """
    parked_ids = await _get_record_ids(parked)
    if parked_ids == copied_ids:
        return
    logger.warning(
        "Collection '%s' changed after the migration copy (%d -> %d records); re-embedding its records",
        parked.name,
        len(copied_ids),
        len(parked_ids),
    )
    await _reembed_into(parked, temp)
    if await _get_record_ids(parked) != parked_ids:
        raise CollectionMigrationAbortedError(
            f"collection '{parked.name}' kept changing during migration; retry the migration"
        )
    # Records deleted since the copy must not survive in the temp collection; records merged in
    # from a collection under the target name may share ids with the copy and must not be removed.
    deleted = (copied_ids - parked_ids) - merged_ids
    if deleted:
        await temp.delete(ids=sorted(deleted))
        logger.info(
            "Removed %d record(s) deleted after the migration copy from collection '%s'", len(deleted), temp.name
        )


async def _strip_migration_metadata(client: AsyncClientAPI, name: str) -> None:
    """Remove the migration bookkeeping keys from the migrated collection's metadata."""
    try:
        migrated = await client.get_collection(name=name)
    except NotFoundError:
        return
    await _remove_migration_metadata(migrated)


async def _merge_and_remove_name(client: AsyncClientAPI, name: str, temp: AsyncCollection) -> set[str]:
    """Re-embed the collection currently at `name` into `temp`, then delete it.

    Takes over a name whose current holder is a collection whose records are being absorbed by
    the migration: either a collection recreated under the name after a crashed migration, or a
    collection created in the window between the old collection being parked and the temp
    collection being renamed into place. A no-op when no collection holds the name. Returns the
    merged record ids.
    """
    try:
        holder = await client.get_collection(name=name)
    except NotFoundError:
        return set()
    merged = await _reembed_into(holder, temp)
    if merged:
        logger.info(
            "Re-embedded %d records written to collection '%s' while the migration was running", len(merged), name
        )
    await client.delete_collection(name)
    return merged


async def _park_live_collection(client: AsyncClientAPI, live: AsyncCollection, name: str) -> AsyncCollection:
    """Re-validate and park the live collection so a crash mid-swap loses nothing.

    Aborts if a concurrent migration renamed or removed the live collection in the meantime.
    """
    current = await get_collection_by_id(client, live.id)
    if current is None or current.name != name:
        raise CollectionMigrationAbortedError(f"collection '{name}' was modified by a concurrent migration; aborting")
    await current.modify(name=_migration_source_name(name))
    return current


async def _swap_collections(
    client: AsyncClientAPI,
    name: str,
    temp: AsyncCollection,
    parked: AsyncCollection,
    copied_ids: set[str],
) -> None:
    """Swap the temp collection into the target name, then delete the parked old collection."""
    # The name is free between parking and the rename below; a concurrent
    # get_or_create_collection may have created a fresh collection there. Absorb its records
    # instead of colliding on the rename; if one is created after this check, the rename may
    # fail, and the next run resumes from the parked collection and merges that collection's
    # records, so nothing is lost.
    merged_ids = await _merge_and_remove_name(client, name, temp)
    await temp.modify(name=name)
    await _absorb_parked_delta(parked, temp, copied_ids, merged_ids)
    await client.delete_collection(_migration_source_name(name))


async def migrate_if_needed(
    client: AsyncClientAPI,
    collection: AsyncCollection,
    params: MigrateIfNeededParams,
) -> AsyncCollection:
    """Return the collection, running a migration first if the embeddings model mismatches or a repair is pending."""
    name = params.name
    result = await get_collection_status(client, collection, name)
    if result.status is CollectionStatus.ABSENT:
        raise CollectionGoneError(f"collection '{name}' no longer exists on the server")
    if result.status is CollectionStatus.MIGRATING:
        raise CollectionMigrationInProgressError(
            f"a migration of collection '{name}' is in progress; retry once it finishes"
        )
    # Read the model off the freshly fetched live collection; the handle's metadata is cached.
    existing_model = get_metadata_value(result.collection or collection, EMBEDDINGS_MODEL_NAME_METADATA_KEY)
    if (
        existing_model != params.embeddings_model.qualified_model_name
        or result.status is CollectionStatus.PENDING_REPAIR
    ):
        if params.mismatch_behavior is not EmbeddingModelMismatchBehavior.MIGRATE:
            if existing_model != params.embeddings_model.qualified_model_name:
                raise EmbeddingsModelMismatchError(
                    f"collection '{name}' was created with embeddings model {existing_model!r}, "
                    f"but {params.embeddings_model.qualified_model_name!r} was requested"
                )
            raise EmbeddingsModelMismatchError(
                f"collection '{name}' has leftovers from a crashed embedding migration; "
                "re-run with the migrate behavior to repair it"
            )
        return await migrate_collection(client, collection, name, params.embeddings_model, params.additional_metadata)
    return collection


async def migrate_collection(
    client: AsyncClientAPI,
    collection: AsyncCollection,
    name: str,
    embeddings_model: ModelConnectionDetails,
    additional_metadata: Mapping[str, str] | None,
) -> AsyncCollection:
    """Re-embed every record of `collection` with a new embedding model and swap the result in.

    Crash-safe: the old collection is parked (renamed) rather than deleted before the replacement
    has taken its name, writers are blocked via the live migration marker, and leftovers from a
    crashed migration make the next run resume from the parked collection. A resume re-stamps a
    fresh marker on the parked collection and, when the live collection still exists, on it as
    well, so it too blocks writers and a concurrent second migration. Returns a fresh handle
    to the migrated collection bound to the new embedding function.
    """
    # Serialize migrations of the same collection within this process; across processes the
    # claim is coordinated through the run-id marker and its post-stamp verification below.
    lock = _migration_lock(name)
    if lock.locked():
        raise CollectionMigrationInProgressError(
            f"a migration of collection '{name}' is in progress in this process; retry once it finishes"
        )
    async with lock:
        return await _migrate_collection(client, collection, name, embeddings_model, additional_metadata)


async def _migrate_collection(
    client: AsyncClientAPI,
    collection: AsyncCollection,
    name: str,
    embeddings_model: ModelConnectionDetails,
    additional_metadata: Mapping[str, str] | None,
) -> AsyncCollection:
    embedding_function = build_embedding_function(embeddings_model)
    # Identifies this run's markers, so a failing run only ever strips markers it stamped itself.
    run_id = uuid.uuid4().hex

    parked = await get_parked_source(client, name)
    now_iso = await _stamp_migration_claim(client, name, collection, parked, run_id)
    source = parked if parked is not None else collection
    if parked is None:
        logger.info(
            "Migrating collection '%s' from embeddings model %r to %r",
            name,
            get_metadata_value(source, EMBEDDINGS_MODEL_NAME_METADATA_KEY),
            embeddings_model.qualified_model_name,
        )
    else:
        logger.info("Resuming migration of collection '%s' from parked collection '%s'", name, parked.name)

    temp: AsyncCollection | None = None
    heartbeat: asyncio.Task[None] | None = None
    temp_name = f"{name}{MIGRATION_TEMP_NAME_PREFIX}{uuid.uuid4().hex[:12]}"
    try:
        await _cleanup_stale_temp_collections(client, source.id, stale_only=parked is None)
        # Carry over the source collection's metadata so the migrated collection is indistinguishable
        # from a newly created one, except for the model name and the migration bookkeeping keys.
        temp = await client.create_collection(
            name=temp_name,
            embedding_function=embedding_function,
            metadata={
                **{k: v for k, v in (source.metadata or {}).items() if k not in _MIGRATION_METADATA_KEYS},
                **(additional_metadata or {}),
                EMBEDDINGS_MODEL_NAME_METADATA_KEY: embeddings_model.qualified_model_name,
                MIGRATION_TEMP_FOR_METADATA_KEY: str(source.id),
                MIGRATION_STARTED_AT_METADATA_KEY: now_iso,
                MIGRATION_LAST_SEEN_AT_METADATA_KEY: now_iso,
                MIGRATION_RUN_ID_METADATA_KEY: run_id,
            },
        )
        # Keep the lease fresh for the whole run: the marker timestamp is the only liveness signal
        # other runs have, and a large re-embedding can outlive MIGRATION_LEASE_PERIOD.
        heartbeat = asyncio.create_task(
            _renew_migration_lease(
                client, {collection.id, temp.id} | ({parked.id} if parked is not None else set()), run_id
            )
        )
        logger.info("Re-embedding records of collection '%s' into temp collection '%s'", name, temp_name)
        copied_ids = await _copy_records(source, temp, name)
        if parked is None:
            parked = await _park_live_collection(client, collection, name)
        await _swap_collections(client, name, temp, parked, copied_ids)
        await _strip_migration_metadata(client, name)
    except BaseException:
        owned_ids = {collection.id}
        if parked is not None:
            owned_ids.add(parked.id)
        if temp is not None:
            owned_ids.add(temp.id)
        await _cleanup_failed_migration(client, temp_name, owned_ids, run_id)
        raise
    finally:
        if heartbeat is not None:
            heartbeat.cancel()
    # The start timestamp is static, so it reflects when the attempt began, including the run
    # before a resume.
    logger.info(
        "Migration of collection '%s' to embeddings model %r completed (started %s)",
        name,
        embeddings_model.qualified_model_name,
        get_metadata_value(parked, MIGRATION_STARTED_AT_METADATA_KEY),
    )
    return await client.get_collection(name=name, embedding_function=embedding_function)


async def _stamp_migration_claim(
    client: AsyncClientAPI,
    name: str,
    collection: AsyncCollection,
    parked: AsyncCollection | None,
    run_id: str,
) -> IsoUtcTimestamp:
    """Stamp this run's markers on the collection(s) and verify the claim held.

    A resume stamps both the parked and the live collection: the fresh marker on the parked
    collection stops a concurrent run from starting a second migration of the same collection,
    and the marker on the live collection blocks writers while its records are re-embedded and
    the collection is taken over. A live collection that was deleted out of band is skipped when
    a parked collection holds the data (writers cannot write to a deleted collection, and the
    swap absorbs whatever collection ends up holding the name); with no parked collection there
    is nothing left to migrate and the run aborts.

    The started-at timestamp is static: it is stamped only when absent, so the value a previous
    (crashed) run stamped survives a resume and marks the start of the whole attempt.

    Returns the stamped last-seen timestamp: the ISO-8601 UTC string also stored in the
    `_migrating_last_seen_at` marker key and re-stamped by the lease heartbeat.
    """
    # Re-fetch the live collection by id, since the handle's metadata is cached by Chroma.
    now_iso = datetime.now(timezone.utc).isoformat()
    live = await get_collection_by_id(client, collection.id)
    if live is None:
        if parked is None:
            raise CollectionGoneError(f"collection '{name}' no longer exists on the server")
        logger.warning(
            "Collection '%s' no longer exists; stamping the migration claim only on the parked collection",
            name,
        )
    # modify() replaces the whole metadata, so the full dict is sent.
    for target in (parked, live):
        if target is None:
            continue
        metadata = {
            **(target.metadata or {}),
            MIGRATION_IN_PROGRESS_METADATA_KEY: True,
            MIGRATION_LAST_SEEN_AT_METADATA_KEY: now_iso,
            MIGRATION_RUN_ID_METADATA_KEY: run_id,
        }
        # The started-at timestamp is static: keep the value stamped by a previous run.
        metadata.setdefault(MIGRATION_STARTED_AT_METADATA_KEY, now_iso)
        await target.modify(metadata=metadata)
    # Verify the claim: modify replaces the whole metadata (last writer wins), so if a concurrent
    # migration stamped over ours, its run id is what remains and a second migration must not run.
    # A missing parked collection aborts (the data source is gone); a missing live collection is
    # tolerated, since it was already gone when the claim was stamped.
    for target in (parked, live):
        if target is None:
            continue
        check = await get_collection_by_id(client, target.id)
        if target is parked and check is None:
            raise CollectionMigrationAbortedError(
                f"parked collection of '{name}' no longer exists; aborting the migration"
            )
        if check is not None and get_metadata_value(check, MIGRATION_RUN_ID_METADATA_KEY) != run_id:
            raise CollectionMigrationInProgressError(f"a concurrent migration claimed collection '{name}'; aborting")
    return now_iso


async def _cleanup_failed_migration(
    client: AsyncClientAPI, temp_name: str, owned_ids: set[uuid.UUID], run_id: str
) -> None:
    """Clean up after a failed migration, guarding every step so it never masks the original error.

    Deletes the temp collection by the name captured at creation (a successful rename updates
    the handle's name, and deleting temp.name afterwards would delete the live collection the
    temp was renamed into), then strips only the markers this run stamped, so a concurrent
    migration's markers are left intact.
    """
    try:
        await safe_delete(client, temp_name)
    except Exception:  # pylint: disable=broad-exception-caught
        logger.warning("Failed to delete the migration temp collection '%s'", temp_name)
    for collection_id in owned_ids:
        try:
            await _strip_markers_if_owned(client, collection_id, run_id)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.warning("Failed to clear the migration markers of collection id %s", collection_id)


async def _renew_migration_lease(client: AsyncClientAPI, collection_ids: set[uuid.UUID], run_id: str) -> None:
    """Re-stamp a fresh last-seen timestamp on the run's collections until cancelled.

    The timestamp is the only liveness signal other runs have; without renewal a large migration
    would outlive MIGRATION_LEASE_PERIOD and be mistaken for a crashed one. Collections whose
    markers no longer carry this run's id (deleted, or re-stamped by another run) are skipped.
    """
    while True:
        await asyncio.sleep(MIGRATION_LEASE_RENEWAL_INTERVAL.total_seconds())
        for collection_id in collection_ids:
            try:
                live = await get_collection_by_id(client, collection_id)
                if live is None or get_metadata_value(live, MIGRATION_RUN_ID_METADATA_KEY) != run_id:
                    continue
                await live.modify(
                    metadata={
                        **(live.metadata or {}),
                        MIGRATION_LAST_SEEN_AT_METADATA_KEY: datetime.now(timezone.utc).isoformat(),
                    }
                )
            except Exception:  # pylint: disable=broad-exception-caught
                logger.warning("Failed to renew the migration lease for collection id %s", collection_id)


def _migration_lock(name: str) -> asyncio.Lock:
    """Return the per-name lock that serializes migrations of the same collection in this process.

    The lock is in-process only: across processes and machines, coordination is best-effort
    through the run-id claim and its post-stamp verification (see the "Concurrent migrations"
    section of documentation/design.md).
    """
    lock = _migration_locks.get(name)
    if lock is None:
        lock = asyncio.Lock()
        _migration_locks[name] = lock
    return lock


# Per-name locks serializing migrations within this process; cross-process/machine coordination
# is the run-id claim, since a local dict cannot span machines.
_migration_locks: dict[str, asyncio.Lock] = {}
