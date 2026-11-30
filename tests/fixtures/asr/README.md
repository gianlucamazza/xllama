# Speech-to-text test fixture

`librispeech-1272-128104-0000.wav` is utterance `1272-128104-0000` of the
LibriSpeech ASR corpus (dev-clean), by Vassil Panayotov, Guoguo Chen, Daniel
Povey and Sanjeev Khudanpur, from <https://www.openslr.org/12>. It is
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The original 16 kHz FLAC was decoded to 16 kHz mono 16-bit PCM WAV. The
audio itself is unchanged (5.855 s, sha256
`6ba71ddda339c469a52fa48a375e17e2487a336f4434ae24ef5118637bbcb925`).

The reference transcript is "MISTER QUILTER IS THE APOSTLE OF THE MIDDLE
CLASSES AND WE ARE GLAD TO WELCOME HIS GOSPEL". `tests/test_asr.cpp` checks
the Whisper transcription of this clip against it.
