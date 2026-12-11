#!/usr/bin/env bash
# Full Paradee-Tamil distillation pipeline on Modal (Track A).
# Every stage is resumable: re-running this script skips finished work
# (gen_teacher resumes from manifest, regen skips audio_cpu shards,
# trainers resume from checkpoints/*/last.pt on the volume).
#
# Prereqs (already done in this workspace):
#   modal profile current   -> sivasub987
#   modal volume put paradee-tamil-data /tmp/ta_sentences_term.txt raw/ta.txt
#     (source: scripts/10_extract_wiki_sentences.py over
#      wickkiey/tamil-wikipedia-chunked, sentence-terminated lines only)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

stage() { echo "===== $1 $(date -Is) ====="; shift; "$@" 2>&1 | tee -a logs/pipeline.log; }

stage build_prompts      modal run modal_app.py --stage build_prompts --n 12000
stage gen_teacher        modal run modal_app.py --stage gen_teacher
stage check_shards       modal run modal_app.py --stage check_shards
stage regen              modal run modal_app.py --stage regen
stage train_text         modal run modal_app.py --stage train_text
stage train_decoder1     modal run modal_app.py --stage train_decoder1
stage train_decoder_gan10 modal run modal_app.py --stage train_decoder_gan10
stage train_decoder_gan3  modal run modal_app.py --stage train_decoder_gan3
stage train_vhead        modal run modal_app.py --stage train_vhead
stage train_vhead_gan    modal run modal_app.py --stage train_vhead_gan
stage export             modal run modal_app.py --stage export

echo "===== DONE $(date -Is) ====="
modal volume ls paradee-tamil-data outputs/paradee_v1.1
