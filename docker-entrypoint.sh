#!/bin/sh
# Drop to PUID:PGID (TrueNAS apps default to 568:568), join any extra groups needed to read
# the NAS share, make sure the writable volumes are usable, then exec the command.
set -eu

log() { echo "[entrypoint] $*"; }

# CAP_SYS_ADMIN (bit 21 of the effective capabilities) lets the keeper mount shares.
has_sys_admin() {
    caps="$(sed -n 's/^CapEff:[[:space:]]*//p' /proc/self/status 2>/dev/null || true)"
    [ -n "$caps" ] && [ $(( (0x$caps >> 21) & 1 )) -eq 1 ]
}

if [ "$(id -u)" -eq 0 ]; then
    uid="${PUID:-568}"
    gid="${PGID:-568}"

    # Primary group: reuse an existing group with that gid, or retarget ours.
    if getent group "$gid" >/dev/null 2>&1; then
        group_name="$(getent group "$gid" | cut -d: -f1)"
    else
        groupmod --gid "$gid" artwork
        group_name=artwork
    fi
    if [ "$(id -u artwork)" != "$uid" ]; then
        usermod --non-unique --uid "$uid" artwork
    fi
    usermod --gid "$group_name" artwork

    # EXTRA_GIDS=1001,1002: supplementary groups, e.g. the NAS "media" group that owns
    # the library share. (Docker's group_add is lost when gosu switches users.)
    if [ -n "${EXTRA_GIDS:-}" ]; then
        set -f
        old_ifs="$IFS"
        IFS=','
        for extra in $EXTRA_GIDS; do
            extra="$(printf '%s' "$extra" | tr -d '[:space:]')"
            case "$extra" in
                ""|*[!0-9]*)
                    [ -z "$extra" ] || log "warning: ignoring invalid EXTRA_GIDS entry '$extra'"
                    continue
                    ;;
            esac
            name="$(getent group "$extra" | cut -d: -f1 || true)"
            if [ -z "$name" ]; then
                name="nasgroup$extra"
                groupadd --gid "$extra" "$name"
            fi
            usermod -aG "$name" artwork
        done
        IFS="$old_ifs"
        set +f
    fi

    # Writable volumes. chown can fail on NFS with root_squash or on SMB mounts; that is
    # fine as long as the directory is already writable, so never abort on it.
    for dir in /data /models "${EXPORT_PATH:-}"; do
        [ -n "$dir" ] || continue
        [ -d "$dir" ] || mkdir -p "$dir" 2>/dev/null || true
        if [ -d "$dir" ]; then
            owner="$(stat -c %u "$dir" 2>/dev/null || echo "")"
            if [ "$owner" != "$uid" ]; then
                chown "$uid:$gid" "$dir" 2>/dev/null \
                    || log "warning: cannot chown $dir (network share?); continuing"
            fi
            if ! gosu artwork test -w "$dir"; then
                log "ERROR: $dir is not writable by uid $uid gid $gid."
                log "       Fix the host directory permissions or set PUID/PGID to its owner."
            fi
        fi
    done
    gosu artwork mkdir -p /data/thumbs /data/cache /data/crops 2>/dev/null || true

    if [ -d /library ] && ! gosu artwork test -r /library -a -x /library; then
        log "ERROR: /library is not readable by uid $uid gid $gid (groups: $(id -G artwork))."
        log "       Set PUID/PGID or EXTRA_GIDS to a user/group that can read the share."
    fi

    # The library mount keeper (app/mountd.py) mounts the location chosen on the setup
    # screen and keeps it mounted, so the board starts even while the NAS is off. It needs
    # CAP_SYS_ADMIN (docker-compose.managed.yml); without it Docker mounts the library.
    # Its socket and status from an earlier run of this container must not linger.
    rm -rf /run/board 2>/dev/null || true
    if [ "${LIBRARY_MOUNTS:-auto}" != "off" ] && has_sys_admin; then
        mkdir -p /run/board
        log "starting the library mount keeper"
        python -m app.mountd &
        mountd_pid=$!
        tries=0
        while [ ! -S /run/board/mountd.sock ] && [ "$tries" -lt 20 ]; do
            kill -0 "$mountd_pid" 2>/dev/null || break
            sleep 0.5
            tries=$((tries + 1))
        done
    fi

    unset SMB_PASSWORD
    exec gosu artwork "$@"
fi

# Already non-root (compose `user:` / TrueNAS run-as): just run.
unset SMB_PASSWORD
exec "$@"
