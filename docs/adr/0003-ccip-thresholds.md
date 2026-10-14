# ADR 0003: Keep CCIP distance thresholds configurable

**Status:** accepted

The CCIP metric head's calibrated difference is authoritative when available; cosine is a
fallback only. Confirmation and suggestion thresholds are separate runtime settings so
uncertain matches remain reviewable instead of silently becoming ground truth.
