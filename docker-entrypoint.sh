#!/bin/sh
set -eu

if [ "$(id -u)" -eq 0 ]; then
    requested_uid="${PUID:-568}"
    requested_gid="${PGID:-568}"
    if ! getent group "$requested_gid" >/dev/null; then
        groupmod --gid "$requested_gid" artwork
    fi
    current_gid="$(id -g artwork)"
    if [ "$current_gid" != "$requested_gid" ]; then
        usermod --gid "$requested_gid" artwork
    fi
    if [ "$(id -u artwork)" != "$requested_uid" ]; then
        usermod --uid "$requested_uid" artwork
    fi
    for dir in /data /models /export; do
        if [ -d "$dir" ] && [ -w "$dir" ]; then
            chown artwork:"$requested_gid" "$dir"
        fi
    done
    exec gosu artwork "$@"
fi

exec "$@"
