#!/usr/bin/env bash
set -eu
case "$1" in
  clice) exe=clice; args=(serve); extension=clice-io.clice; entry=clice/bin/clice ;;
  basedpyright) exe=basedpyright-langserver; args=(--stdio); extension=detachhead.basedpyright; entry=dist/server.js ;;
  *) exit 2 ;;
esac
if command -v "$exe" >/dev/null; then exec "$exe" "${args[@]}"; fi
# Remote SSH / attached-container extensions are installed on the server host.
shopt -s nullglob
for dir in "${VSCODE_AGENT_FOLDER:-$HOME/.vscode-server}/extensions" "$HOME/.vscode/extensions"; do
  files=("$dir/$extension-"*/"$entry")
  ((${#files[@]})) || continue
  latest=$(printf '%s\n' "${files[@]}" | sort -V | tail -1)
  if [[ $exe == clice ]]; then exec "$latest" "${args[@]}"; fi
  exec node "$latest" "${args[@]}"
done
printf 'Install %s on PATH or the %s extension on this host.\n' "$exe" "$extension" >&2
exit 127
