# Select the same feature for cargo and maturin.
hsrl_rules="${HSRL_RULES:-37.2.2-hsrl}"
hsrl_features=()
case "$hsrl_rules" in
    37.0.3) hsrl_features=(--no-default-features) ;;
    37.2-hsrl|37.2.2-hsrl) hsrl_features=(--features season15) ;;
    *) printf 'Unknown HSRL rules profile: %s\n' "$hsrl_rules" >&2; exit 2 ;;
esac
