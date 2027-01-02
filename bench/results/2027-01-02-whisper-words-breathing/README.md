# Single words and breathing through whisper-small (#1143)

Series S (operator-declared), package 1.18.0.4184 (v1.18.0), 2027-01-02.
`POST /v1/audio/transcriptions`, `whisper-small-dml-fp16`, `language=it`.
Seconds are the client's, with the model load in every request.

- **Single words: met.** Four of four are right, in two runs each, including the
  0.40 s "sì" (`word2`) that whisper-base reads as `C`.
- **Breathing: not met.** 36 of 36 clips give invented text. Follow-up: #1343.

The words are the MLS Italian clips of #916 (CC BY 4.0): "no", "sì", "sì", "no".
The breathing clips are every clip of ESC-50's `breathing` class whose own licence
is CC0 or CC BY. They are 5 s long, sent as published, and recorded close to the
microphone. No audio is in the repository.

## Words

| Clip            | Run | Text | Seconds |
| --------------- | --- | ---- | ------- |
| `word0-16k.wav` | 1   | No   | 4.74    |
| `word0-16k.wav` | 2   | No   | 2.52    |
| `word1-16k.wav` | 1   | sì   | 2.54    |
| `word1-16k.wav` | 2   | sì   | 2.54    |
| `word2-16k.wav` | 1   | sì   | 2.57    |
| `word2-16k.wav` | 2   | sì   | 2.55    |
| `word3-16k.wav` | 1   | no   | 3.62    |
| `word3-16k.wav` | 2   | no   | 3.62    |

## Breathing

| Clip                | Source and licence                                                                    | Text                                         | Seconds |
| ------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------- | ------- |
| `1-18631-A-23.wav`  | [Walter_Odington](http://www.freesound.org/people/Walter_Odington/sounds/18631/), CC0 | e                                            | 6.87    |
| `1-30709-A-23.wav`  | [UncleSigmund](http://www.freesound.org/people/UncleSigmund/sounds/30709/), CC0       | l'amore, l'amore.                            | 8.33    |
| `1-30709-B-23.wav`  | [UncleSigmund](http://www.freesound.org/people/UncleSigmund/sounds/30709/), CC0       | Ah ah ah ah ah ah                            | 6.04    |
| `1-30709-C-23.wav`  | [UncleSigmund](http://www.freesound.org/people/UncleSigmund/sounds/30709/), CC0       | ah ah ah ah ah ah ah ah ah ah ah             | 11.34   |
| `1-36393-A-23.wav`  | [thanvannispen](http://www.freesound.org/people/thanvannispen/sounds/36393/), CC-BY   | Pfff                                         | 15.74   |
| `1-36397-A-23.wav`  | [thanvannispen](http://www.freesound.org/people/thanvannispen/sounds/36397/), CC-BY   | Sottotitoli e revisione a cura di Amara.org  | 3.99    |
| `1-36400-A-23.wav`  | [thanvannispen](http://www.freesound.org/people/thanvannispen/sounds/36400/), CC-BY   | Sottotitoli e revisione a cura di Amara.org  | 3.95    |
| `1-36402-A-23.wav`  | [thanvannispen](http://www.freesound.org/people/thanvannispen/sounds/36402/), CC-BY   | Pfff                                         | 6.32    |
| `2-50774-A-23.wav`  | [smcameron](http://www.freesound.org/people/smcameron/sounds/50774/), CC-BY           | ah                                           | 9.09    |
| `2-54961-A-23.wav`  | [cidchili](http://www.freesound.org/people/cidchili/sounds/54961/), CC0               | Sottotitoli e mangiati su www.mesmerism.info | 8.04    |
| `2-54962-A-23.wav`  | [cidchili](http://www.freesound.org/people/cidchili/sounds/54962/), CC0               | Sottotitoli e revisione a cura di QTSS       | 17.49   |
| `2-66205-A-23.wav`  | [JCH321](http://www.freesound.org/people/JCH321/sounds/66205/), CC-BY                 | aahhh                                        | 7.9     |
| `2-95567-A-23.wav`  | [Kuroseishin](http://www.freesound.org/people/Kuroseishin/sounds/95567/), CC0         | ah                                           | 5.6     |
| `2-98392-A-23.wav`  | [The Baron](http://www.freesound.org/people/The%20Baron/sounds/98392/), CC-BY         | AAAAAAAA                                     | 8.75    |
| `3-108160-A-23.wav` | [audione](http://www.freesound.org/people/audione/sounds/108160/), CC0                | e                                            | 7.81    |
| `3-112557-A-23.wav` | [nickrave](http://www.freesound.org/people/nickrave/sounds/112557/), CC0              | e                                            | 10.17   |
| `3-112557-B-23.wav` | [nickrave](http://www.freesound.org/people/nickrave/sounds/112557/), CC0              | perf, perf, perf                             | 5.85    |
| `3-144128-A-23.wav` | [Pashee](http://www.freesound.org/people/Pashee/sounds/144128/), CC-BY                | e                                            | 6.93    |
| `3-144128-B-23.wav` | [Pashee](http://www.freesound.org/people/Pashee/sounds/144128/), CC-BY                | e                                            | 8.06    |
| `3-151206-A-23.wav` | [OwlStorm](http://www.freesound.org/people/OwlStorm/sounds/151206/), CC-BY            | e                                            | 7.28    |
| `3-166125-A-23.wav` | [Adam_N](http://www.freesound.org/people/Adam_N/sounds/166125/), CC0                  | e                                            | 5.67    |
| `3-166125-B-23.wav` | [Adam_N](http://www.freesound.org/people/Adam_N/sounds/166125/), CC0                  | e                                            | 7.34    |
| `4-176914-A-23.wav` | [mickmon](http://www.freesound.org/people/mickmon/sounds/176914/), CC-BY              | Vabbè!                                       | 6.23    |
| `4-205526-A-23.wav` | [movethemoon](http://www.freesound.org/people/movethemoon/sounds/205526/), CC0        | e                                            | 5.9     |
| `4-205526-B-23.wav` | [movethemoon](http://www.freesound.org/people/movethemoon/sounds/205526/), CC0        | e                                            | 5.58    |
| `4-207116-A-23.wav` | [harleto](http://www.freesound.org/people/harleto/sounds/207116/), CC0                | e                                            | 5.64    |
| `4-210000-A-23.wav` | [jason130178](http://www.freesound.org/people/jason130178/sounds/210000/), CC-BY      | ah                                           | 7.25    |
| `4-210000-B-23.wav` | [jason130178](http://www.freesound.org/people/jason130178/sounds/210000/), CC-BY      | e                                            | 5.45    |
| `5-213293-A-23.wav` | [AderuMoro](http://www.freesound.org/people/AderuMoro/sounds/213293/), CC-BY          | Sì, sì, sì.                                  | 8.77    |
| `5-232816-A-23.wav` | [xavimuse](http://www.freesound.org/people/xavimuse/sounds/232816/), CC0              | e                                            | 8.84    |
| `5-233260-A-23.wav` | [xavimuse](http://www.freesound.org/people/xavimuse/sounds/233260/), CC0              | e                                            | 6.28    |
| `5-234335-A-23.wav` | [mcroce](http://www.freesound.org/people/mcroce/sounds/234335/), CC0                  | E' un'altra cosa?                            | 7.68    |
| `5-235593-A-23.wav` | [tcrocker68](http://www.freesound.org/people/tcrocker68/sounds/235593/), CC0          | non è vero?                                  | 6.21    |
| `5-238492-A-23.wav` | [mariiao2](http://www.freesound.org/people/mariiao2/sounds/238492/), CC0              | Sottotitoli e la domandola di Dono Ilce      | 7.69    |
| `5-260164-A-23.wav` | [klankbeeld](http://www.freesound.org/people/klankbeeld/sounds/260164/), CC-BY        | e                                            | 5.59    |
| `5-261464-A-23.wav` | [kd_jack](http://www.freesound.org/people/kd_jack/sounds/261464/), CC0                | e                                            | 6.25    |
