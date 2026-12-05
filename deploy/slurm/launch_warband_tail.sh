#!/usr/bin/env bash
set -euo pipefail
root=$(realpath "$1")
stage=$2
case "$stage" in
    shard)
        idx=$SLURM_ARRAY_TASK_ID
        split=train
        if ((idx >= 8)); then split=holdout; idx=$((idx - 8)); fi
        jobs=()
        for k in 0 1 2 3; do
            part=$((idx * 4 + k))
            (
                file="$root/shards/$split-$part.jsonl"
                "$root/validate" reserve "$split" "$part" 32 "$file.partial"
                mv "$file.partial" "$file"
            ) &
            jobs+=($!)
        done
        for job in "${jobs[@]}"; do wait "$job"; done
        ;;
    seal)
        previous=$(realpath "$3")
        (cd "$previous" && sha256sum --quiet -c banks.sha256)
        cd "$root"
        jobs=()
        for split in train holdout; do
            files=(shards/"$split"-*.jsonl)
            test "${#files[@]}" = 32
            ./validate "$previous/banks/$split.jsonl" "banks/$split.jsonl" "banks/$split-tracks.json" "$split" \
                "${files[@]}" > "banks/$split-proof.json" &
            jobs+=($!)
        done
        for job in "${jobs[@]}"; do wait "$job"; done
        sha256sum banks/* > banks.sha256
        ;;
    *) exit 2 ;;
esac
