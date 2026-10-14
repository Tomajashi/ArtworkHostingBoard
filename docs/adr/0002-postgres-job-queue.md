# ADR 0002: Use PostgreSQL as the job queue

**Status:** accepted

Jobs live in the same PostgreSQL database as the library metadata. Claims use row locking
with `SKIP LOCKED`; dedupe keys prevent duplicate pending/running work. This avoids a second
broker and lets API and worker processes share job state.
