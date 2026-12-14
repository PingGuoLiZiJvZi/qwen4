#!/usr/bin/env bash
set -euo pipefail
cd /deployment
for name in b1 b2 transfer; do
  src=mega/$name
  out=cache/mega/$name
  key=$(sha256sum "$src"/{CMakeLists.txt,*.cpp,*.h} | sha256sum | cut -c1-16)
  if [[ -s "$out/libmega_$name.so" && $(cat "$out/key" 2>/dev/null) == "$key-$IMAGE_ID" ]]; then
    echo "Mega $name cache hit $key"
    continue
  fi
  echo "Building Mega $name $key"
  mkdir -p "$out"
  tmp=$(mktemp -d)
  cmake -S "$src" -B "$tmp" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$tmp" -j4
  install -m755 "$tmp/libmega_$name.so" "$out/libmega_$name.so.tmp"
  mv "$out/libmega_$name.so.tmp" "$out/libmega_$name.so"
  echo "$key-$IMAGE_ID" > "$out/key"
  rm -rf "$tmp"
done
