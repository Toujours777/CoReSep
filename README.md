# CoReSep

Code for **CoReSep: Input Composition for Unifying Speech Separation and Target
Speaker Extraction with a Pretrained Speech Foundation Model** (ICLR 2027).

[Audio demos](https://toujours777.github.io/CoReSep-Demo/)

One WavLM model performs both tasks; the task is specified by the input alone:

| Task | Encoder input (after the CNN front end) | Output |
| --- | --- | --- |
| Speech separation (SS) | `[mixture; ...; mixture]`, K copies | K streams, one per speaker |
| Target speaker extraction (TSE) | `[enrollment; mixture]` | 1 stream, the enrolled speaker |

A conditional flow-matching (CFM) module and a mel vocoder then turn each stream
into a 16 kHz waveform. If K exceeds the number of speakers, the surplus streams
fall to a silence representation, so the speaker count can be read from the output.

## Installation

Tested with Python 3.10.

```bash
pip install -r requirements.txt
```

## Checkpoints

This repository currently contains code only. Trained CoReSep weights are not
released yet, so inference requires training the model first (see [Training](#training)).

Put these public files into `checkpoints/`:

| File | Needed for | Source |
| --- | --- | --- |
| `WavLM-Large.pt` | training (encoder initialization and targets), evaluation, speaker counting | [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) |
| `Vocoder_Mel-16k.pt` | CFM training, inference | [StuPASE](https://huggingface.co/cisco-ai/stupase) |

The export commands in [Training](#training) create the other two files,
`CoReSep_Encoder.pt` and `CoReSep_CFM.pt`.

## Inference

```bash
# separation, known number of speakers
python infer.py --mixture mix.wav --n_spk 2 --out_dir output
# separation, unknown number of speakers (2-4)
python infer.py --mixture mix.wav --out_dir output
# target speaker extraction
python infer.py --mixture mix.wav --enroll enroll.wav --out_dir output
```

The model was trained with 3 s enrollments. Outputs are peak-normalized to 0.5.

## Evaluation on LibriMix

Generate Libri2Mix and Libri3Mix (16 kHz, `min`) with
[LibriMix](https://github.com/JorisCos/LibriMix), and the Libri4Mix test set with
`scripts/generate_libri4mix_test.sh <storage_dir> <librimix_repo_dir>`. Then:

```bash
python evaluate_librimix.py --mix_dir Libri3Mix/wav16k/min/test/mix_both --n_spk 3 --out_dir results/libri3mix_both
# unknown number of speakers
python evaluate_librimix.py --mix_dir Libri3Mix/wav16k/min/test/mix_both --n_spk 3 --out_dir results/libri3mix_both \
    --mode ss --count_speakers
```

This writes the enhanced files with matching `inf.scp` / `ref.scp` lists for your
metric tools. The metrics themselves are not part of this repository.

## Training

Expected data layout (paths are set in the configs):

```
data/LibriSpeech/{train-clean-100,train-clean-360,train-other-500,dev-clean}/<speaker>/<chapter>/*.flac
data/wham_noise/{tr,cv}/*.wav
```

Mixtures are created on the fly. `batch_size` is per GPU.

```bash
# stage 1: encoder. Before the 3- and 4-speaker runs, set student_ckpt in the
# config to the last checkpoint of the previous run.
python train_encoder.py -C configs/train_encoder_2spk.yaml -D 0,1,2,3
python train_encoder.py -C configs/train_encoder_3spk.yaml -D 0,1,2,3
python train_encoder.py -C configs/train_encoder_4spk.yaml -D 0,1,2,3
python -m utils.export_checkpoint encoder --config exp/encoder_4spk_<date>/config.yaml \
    --ckpt exp/encoder_4spk_<date>/checkpoints/model_XXX.tar --out checkpoints/CoReSep_Encoder.pt

# stage 2: CFM on the frozen encoder
python train_cfm.py -C configs/train_cfm.yaml -D 0,1,2,3
python -m utils.export_checkpoint cfm --config exp/cfm_<date>/config.yaml \
    --ckpt exp/cfm_<date>/checkpoints/model_XXX.tar --out checkpoints/CoReSep_CFM.pt
```

### Notes on the configs

Each config runs 100k steps with a batch size for four 48 GB GPUs. If you change
the number of GPUs, adjust `batch_size`, `epochs` and the scheduler steps.

- We trained the encoder in stages, each warm-started from the previous one
  (`student_ckpt`): 2 speakers, then 2-3, then 2-4.
- Our LibriSpeech training data was denoised beforehand. The configs point to the
  original LibriSpeech.

## License

Apache License 2.0, see [LICENSE](LICENSE). Third-party code is listed in
[NOTICE](NOTICE), with the license texts in [licenses/](licenses).

## Acknowledgements

This code builds on [PASE / StuPASE](https://github.com/cisco-open/pase),
[SenSE](https://github.com/ASLP-lab/SenSE), [F5-TTS](https://github.com/SWivid/F5-TTS),
[WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) and
[WavTokenizer](https://github.com/jishengpeng/WavTokenizer).

## Citation

```bibtex
@inproceedings{gao2027coresep,
  title     = {{CoReSep}: Input Composition for Unifying Speech Separation and Target Speaker Extraction with a Pretrained Speech Foundation Model},
  author    = {Gao, Jun and Rong, Xiaobin and Wang, Dahan and Wang, Yushi and Hua, Wentao and Yang, Yifei and Liu, Chengwei and Lu, Jing},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
