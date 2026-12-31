#!/bin/sh
# Source this file from formal/. Never change the user's default toolchain.
if ! command -v lake >/dev/null 2>&1 || ! command -v lean >/dev/null 2>&1; then
    export ELAN_HOME="$PWD/.elan"
    export PATH="$ELAN_HOME/bin:$PATH"
    if [ ! -x "$ELAN_HOME/bin/elan" ]; then
        case "$(uname -s)-$(uname -m)" in
            Darwin-arm64)
                target=aarch64-apple-darwin
                digest=168e74a381e01c4d6d322f04dc72ab08fec416cbfb3aaa7805f209231f61acf6 ;;
            Darwin-x86_64)
                target=x86_64-apple-darwin
                digest=bc2d0b6e303237480fe03080469f758748775a3f84d84c979e6ecce0517f425e ;;
            Linux-aarch64)
                target=aarch64-unknown-linux-gnu
                digest=bcbd317af7c5b6a14c55cbaa601045f4bd2513ec36ae38cc0764bd894e270695 ;;
            Linux-x86_64)
                target=x86_64-unknown-linux-gnu
                digest=797beeb1244d07a6887942f85b32b5c03339c5a69adbb24ffa6ca747eb6bd5e4 ;;
            *) echo "Install elan for this platform and put lean and lake on PATH." >&2; exit 1 ;;
        esac
        (
            dir=$(mktemp -d)
            trap 'rm -f "$dir/elan.tar.gz" "$dir/elan-init"; rmdir "$dir"' EXIT
            echo "Installing project-local elan v4.5.0 ($target)"
            curl -fsSL --retry 3 "https://github.com/leanprover/elan/releases/download/v4.5.0/elan-$target.tar.gz" -o "$dir/elan.tar.gz"
            python3 -c 'import hashlib,sys
if hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest() != sys.argv[2]:
    sys.exit("elan archive checksum mismatch")' "$dir/elan.tar.gz" "$digest"
            tar -xzf "$dir/elan.tar.gz" -C "$dir" elan-init
            "$dir/elan-init" -y --no-modify-path --default-toolchain none
        )
    fi
fi
