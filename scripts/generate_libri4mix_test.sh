#!/bin/bash
# Build the 4-speaker test set Libri4Mix/wav16k/min/test with the official,
# unmodified LibriMix scripts (https://github.com/JorisCos/LibriMix).
#
# LibriMix ships metadata for 2 and 3 speakers only, so the metadata is created
# first (scripts/create_librimix_metadata.py) and the audio afterwards
# (scripts/create_librimix_from_metadata.py).
#
# Usage:
#   scripts/generate_libri4mix_test.sh <storage_dir> [librimix_repo_dir]
#
#   storage_dir        must contain LibriSpeech/test-clean and wham_noise/tt
#   librimix_repo_dir  clone of the LibriMix repository (default: current folder)
set -euo pipefail

storage_dir=${1:?"usage: $0 <storage_dir> [librimix_repo_dir]"}
librimix_repo=${2:-$(pwd)}

n_src=4
freqs="16k"
modes="min"
types="mix_clean mix_both"

librispeech_dir=$storage_dir/LibriSpeech
wham_dir=$storage_dir/wham_noise
ls_md_dir=$storage_dir/libri4mix_work/librispeech_md  # test-clean.csv only, so that dev/train are skipped
libri4mix_md_dir=$storage_dir/metadata/Libri4Mix

[ -d "$librimix_repo/scripts" ] || { echo "$librimix_repo/scripts not found; pass the LibriMix repository as 2nd argument"; exit 1; }
[ -d "$librispeech_dir/test-clean" ] || { echo "$librispeech_dir/test-clean not found (https://www.openslr.org/12)"; exit 1; }
[ -d "$wham_dir/tt" ] || { echo "$wham_dir/tt not found; the LibriMix scripts need WHAM! noise even for mix_clean"; exit 1; }

mkdir -p "$ls_md_dir" "$libri4mix_md_dir"
cp -f "$librimix_repo/metadata/LibriSpeech/test-clean.csv" "$ls_md_dir/"

echo "[1/2] metadata"
python "$librimix_repo/scripts/create_librimix_metadata.py" \
  --librispeech_dir "$librispeech_dir" \
  --librispeech_md_dir "$ls_md_dir" \
  --wham_dir "$wham_dir" \
  --wham_md_dir "$librimix_repo/metadata/Wham_noise" \
  --metadata_outdir "$libri4mix_md_dir" \
  --n_src $n_src

echo "[2/2] audio"
python "$librimix_repo/scripts/create_librimix_from_metadata.py" \
  --librispeech_dir "$librispeech_dir" \
  --wham_dir "$wham_dir" \
  --metadata_dir "$libri4mix_md_dir" \
  --librimix_outdir "$storage_dir" \
  --n_src $n_src \
  --freqs $freqs \
  --modes $modes \
  --types $types

echo "done -> $storage_dir/Libri4Mix/wav16k/min/test"
