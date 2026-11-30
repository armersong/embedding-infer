#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"

platform="gnu"
if [[ $# -gt 0 && "$1" != -* ]]; then
  platform="$1"
  shift
fi

host="$(rustc -vV | awk '/^host: / { print $2 }')"
target_args=()
binary="${root}/target/release/rust-embed-engine"

case "$platform" in
  gnu) ;;
  musl)
    case "$host" in
      *-linux-gnu) target="${host%-gnu}-musl" ;;
      *)
        echo "host ${host} has no musl mapping" >&2
        exit 1
        ;;
    esac
    if command -v rustup >/dev/null 2>&1; then
      if ! rustup target list --installed | grep -qx "$target"; then
        rustup target add "$target"
      fi
    fi
    cc_var="CC_${target//-/_}"
    if [[ -z "${!cc_var:-}" ]] && command -v musl-gcc >/dev/null 2>&1; then
      export "${cc_var}=musl-gcc"
    fi
    target_args=(--target "$target")
    binary="${root}/target/${target}/release/rust-embed-engine"
    ;;
  *)
    echo "usage: ./build.sh [gnu|musl] [cargo args...]" >&2
    exit 2
    ;;
esac

cargo build --release "${target_args[@]}" "$@"
echo "release binary: ${binary}"
