#!/bin/sh
# Apply the library location chosen in the web UI (Settings -> Library).
#
# Docker, not the board, mounts the library share, so a new share address is applied here,
# on the host that runs Docker:
#   1. reads the pending change from the running app (`board library-target`)
#   2. test-mounts the new share with Docker and lists it; stops if that fails
#   3. updates .env (old file kept as .env.bak) and recreates the library mount
#
# Nothing changes unless the test mount works. Passwords never pass through the web UI: the
# current SMB_PASSWORD in .env is used, or --ask-password prompts for a new one.
#
#   sh scripts/set-library.sh [--ask-password] [--yes]
set -eu

ASK_PASSWORD=0
YES=0
for arg in "$@"; do
  case "$arg" in
    --ask-password) ASK_PASSWORD=1 ;;
    --yes|-y) YES=1 ;;
    *) echo "usage: $0 [--ask-password] [--yes]" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.."
ENV_FILE=.env
[ -f "$ENV_FILE" ] || { echo ".env not found in $(pwd)" >&2; exit 1; }

unquote() {
  case "$1" in
    \'*\') v=${1#\'}; printf '%s' "${v%\'}" ;;
    \"*\") v=${1#\"}; printf '%s' "${v%\"}" ;;
    *) printf '%s' "$1" ;;
  esac
}

env_value() {  # last assignment of $1 in .env, unquoted
  line=$(grep -E "^[[:space:]]*$1[[:space:]]*=" "$ENV_FILE" | tail -n 1 || true)
  unquote "$(printf '%s' "${line#*=}" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
}

TARGET=$(mktemp)
NEW_ENV=$(mktemp)
PROBE=""
cleanup() {
  rm -f "$TARGET" "$NEW_ENV" "$NEW_ENV.next"
  if [ -n "${PROBE:-}" ]; then
    docker volume rm "$PROBE" > /dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

valid_key() {
  case "$1" in
    LIBRARY_SOURCE|LIBRARY_HOST_PATH|LIBRARY_MODE|NAS_HOST|SMB_SHARE|SMB_VERSION|SMB_USERNAME|SMB_PASSWORD|NFS_EXPORT|NFS_VERSION|LIBRARY_CLIENT_PATH)
      return 0 ;;
    *) return 1 ;;
  esac
}

check_no_ctl() {
  if printf '%s' "$2" | LC_ALL=C grep -q '[[:cntrl:]]'; then
    echo "$1 contains control characters" >&2
    exit 1
  fi
}

# 1. what the web UI asked for
if ! docker compose exec -T app board library-target > "$TARGET"; then
  echo "could not reach the app container; is the board running (docker compose ps)?" >&2
  exit 1
fi
if ! grep -q '=' "$TARGET"; then
  echo "No pending library change. Choose one in the web UI: Settings -> Library."
  exit 0
fi

target_value() {
  awk -v k="$1" 'index($0, k "=") == 1 { v = substr($0, length(k) + 2) } END { printf "%s", v }' "$TARGET"
}
wanted() {  # pending value, or the current one from .env
  if awk -v k="$1" 'index($0, k "=") == 1 { f = 1 } END { exit(f ? 0 : 1) }' "$TARGET"; then
    target_value "$1"
  else
    env_value "$1"
  fi
}

while IFS= read -r line; do
  case "$line" in
    *=*)
      key=${line%%=*}
      if ! valid_key "$key"; then
        echo "unexpected key from app: $key" >&2
        exit 1
      fi
      check_no_ctl "$key" "${line#*=}"
      ;;
    "") ;;
    *) echo "unexpected line from app" >&2; exit 1 ;;
  esac
done < "$TARGET"

SOURCE=$(target_value LIBRARY_SOURCE)
sed -i.tmp '/^LIBRARY_SOURCE=/d' "$TARGET" && rm -f "$TARGET.tmp"

if [ "$ASK_PASSWORD" = 1 ]; then
  printf 'SMB password for %s@%s: ' "$(wanted SMB_USERNAME)" "$(wanted NAS_HOST)"
  stty -echo 2>/dev/null || true
  IFS= read -r PASSWORD
  stty echo 2>/dev/null || true
  echo
  printf 'SMB_PASSWORD=%s\n' "$PASSWORD" >> "$TARGET"
fi

echo "Library change ($SOURCE):"
while IFS= read -r line; do
  key=${line%%=*}
  if [ "$key" = SMB_PASSWORD ]; then
    printf '  %-18s (new password)\n' "$key"
  else
    printf '  %-18s %s  ->  %s\n' "$key" "$(env_value "$key")" "${line#*=}"
  fi
done < "$TARGET"

# 2. test-mount the new location before touching anything
CID=$(docker compose ps -q app | head -n 1)
[ -n "$CID" ] || { echo "the app container is not running" >&2; exit 1; }
IMAGE=$(docker inspect --format '{{.Config.Image}}' "$CID")
LIBRARY_VOLUME=$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/library"}}{{.Name}}{{end}}{{end}}' "$CID")
HOST=$(wanted NAS_HOST)
case "$SOURCE" in
  bind)
    FOLDER=$(wanted LIBRARY_HOST_PATH)
    [ -d "$FOLDER" ] || { echo "folder not found: $FOLDER" >&2; exit 1; }
    COUNT=$(ls -A "$FOLDER" | wc -l)
    ;;
  smb|nfs)
    if ! printf '%s' "$HOST" | grep -Eq '^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$|^\[?[0-9A-Fa-f:]+\]?$'; then
      echo "invalid NAS_HOST: $HOST" >&2
      exit 1
    fi
    MODE=$(wanted LIBRARY_MODE)
    case "$MODE" in rw|ro) ;; *) echo "invalid LIBRARY_MODE: $MODE" >&2; exit 1 ;; esac
    PROBE="artwork-board-probe-$$"
    if [ "$SOURCE" = smb ]; then
      SHARE=$(wanted SMB_SHARE)
      USER=$(wanted SMB_USERNAME)
      VER=$(wanted SMB_VERSION)
      PASS=$(wanted SMB_PASSWORD)
      case "$PASS$USER$SHARE$VER" in *,*) echo "SMB fields cannot contain a comma" >&2; exit 1 ;; esac
      docker volume create --driver local --opt type=cifs \
        --opt "device=//$HOST/$SHARE" \
        --opt "o=addr=$HOST,username=$USER,password=$PASS,vers=$VER,$MODE,iocharset=utf8,noserverino" \
        "$PROBE" > /dev/null
    else
      EXPORT=$(wanted NFS_EXPORT)
      VER=$(wanted NFS_VERSION)
      case "$EXPORT$VER" in *,*) echo "NFS fields cannot contain a comma" >&2; exit 1 ;; esac
      docker volume create --driver local --opt type=nfs \
        --opt "device=:$EXPORT" \
        --opt "o=addr=$HOST,nfsvers=$VER,$MODE,soft,timeo=150,retrans=3" \
        "$PROBE" > /dev/null
    fi
    echo "Test-mounting the new location..."
    if ! LISTING=$(docker run --rm --entrypoint ls -v "$PROBE:/probe:ro" "$IMAGE" -A /probe); then
      docker volume rm "$PROBE" > /dev/null 2>&1 || true
      PROBE=""
      echo "Docker could not mount the new location (wrong address, share, user or password?). Nothing was changed." >&2
      exit 1
    fi
    docker volume rm "$PROBE" > /dev/null 2>&1 || true
    PROBE=""
    COUNT=$(printf '%s' "$LISTING" | grep -c . || true)
    ;;
  *)
    echo "unsupported LIBRARY_SOURCE: $SOURCE" >&2
    exit 1
    ;;
esac
echo "OK: the new location is reachable ($COUNT entries at the top level)."
[ "$COUNT" -gt 0 ] || echo "WARNING: it is empty. Check the folder path before applying." >&2

if [ "$YES" != 1 ]; then
  printf 'Apply it and restart the board? (y/N) '
  read -r answer
  case "$answer" in y|Y|yes|YES) ;; *) echo "Cancelled; nothing changed."; exit 1 ;; esac
fi

# 3. write .env and recreate the mount (Docker caches volume options, so drop the volume)
umask 077
cp "$ENV_FILE" .env.bak
chmod 600 .env.bak 2>/dev/null || true
cp "$ENV_FILE" "$NEW_ENV"
while IFS= read -r line; do
  key=${line%%=*}
  value=${line#*=}
  case "$value" in
    *\'*) echo "$key contains a single quote; edit .env by hand" >&2; exit 1 ;;
  esac
  if printf '%s' "$value" | grep -Eq '^[A-Za-z0-9._/:@+-]*$'; then rendered=$value; else rendered="'$value'"; fi
  K="$key" V="$rendered" awk '
    BEGIN { done = 0 }
    {
      eq = index($0, "=")
      if (eq > 1) {
        lhs = substr($0, 1, eq - 1)
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", lhs)
        if (lhs == ENVIRON["K"]) {
          print ENVIRON["K"] "=" ENVIRON["V"]
          done = 1
          next
        }
      }
      print
    }
    END { if (!done) print ENVIRON["K"] "=" ENVIRON["V"] }
  ' "$NEW_ENV" > "$NEW_ENV.next"
  mv "$NEW_ENV.next" "$NEW_ENV"
done < "$TARGET"
cat "$NEW_ENV" > "$ENV_FILE"
echo "Updated .env (previous version: .env.bak)."

docker compose down
if [ "$SOURCE" != bind ] && [ -n "$LIBRARY_VOLUME" ]; then docker volume rm "$LIBRARY_VOLUME" > /dev/null; fi
docker compose up -d --wait
docker compose exec -T app board library-target --clear

echo
echo "Done. New files are picked up by the next scan (Processing -> Scan library now)."
echo "Artwork that is no longer under the library shows as missing once a scan confirms it;"
echo "see docs/DOCKER_SETUP.md, 'Changing the library location'."
