# Source this: exports the same settings app/config.py reads, in the same order
# of precedence (shell environment, backend/.env, platforms/<name>.env).
_backend="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_load() {   # KEY=VALUE lines only; never replaces a variable that is already set
  local line key val
  [[ -f "$1" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    key="${BASH_REMATCH[1]}"; val="${BASH_REMATCH[2]}"
    [[ -n "${!key+x}" ]] && continue
    val="${val%$'\r'}"; val="${val#\"}"; val="${val%\"}"
    export "$key=${val//'${HOME}'/$HOME}"
  done < "$1"
}
_load "$_backend/.env"
KKM_PLATFORM="${KKM_PLATFORM:-auto}"
if [[ "$KKM_PLATFORM" == auto ]]; then
  [[ "$(uname -s)" == Darwin ]] && KKM_PLATFORM=macos || KKM_PLATFORM=linux
fi
export KKM_PLATFORM
[[ -f "$_backend/platforms/$KKM_PLATFORM.env" ]] || { echo "Unknown KKM_PLATFORM: $KKM_PLATFORM" >&2; exit 1; }
_load "$_backend/platforms/$KKM_PLATFORM.env"
unset -f _load
